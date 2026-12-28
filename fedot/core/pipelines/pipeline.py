from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from os import PathLike
from time import monotonic
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import func_timeout

from golem.core.dag.graph import Graph
from golem.core.dag.graph_delegate import GraphDelegate
from golem.core.dag.graph_node import GraphNode
from golem.core.dag.graph_utils import distance_to_primary_level, graph_structure
from golem.core.dag.linked_graph import LinkedGraph
from golem.core.log import default_log
from golem.core.optimisers.timer import Timer
from golem.core.paths import copy_doc
from golem.utilities.serializable import Serializable
from golem.visualisation.graph_viz import NodeColorType

from fedot.core.caching.evaluation_session import PredictionCacheSession
from fedot.core.caching.operations_cache import OperationsCache
from fedot.core.caching.predictions_cache import PredictionsCache
from fedot.core.data.input_data.data import InputData
from fedot.core.data.multimodal.multi_modal import MultiModalData
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.data_operation import DataOperation
from fedot.core.operations.model import Model
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof.execution import CrossFitResult, PipelineOOFExecutor
from fedot.core.pipelines.pipeline_rules import (
    build_pipeline_postprocess_plan,
    resolve_pipeline_predict_modes,
    OutputModeEnum,
)
from fedot.core.pipelines.schemas import validate_pipeline_is_fitted
from fedot.core.pipelines.template import PipelineTemplate
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.core.visualisation.pipeline_specific_visuals import PipelineVisualizer
from fedot.preprocessing.service.obligatory_service import ObligatoryService
from fedot.utilities.composer_timer import fedot_composer_timer

ERROR_PREFIX = 'Invalid pipeline configuration:'

_NATIVE_TIME_LIMITED_OPERATIONS = frozenset({
    'catboost', 'catboostreg',
    'lgbm', 'lgbmreg',
    'xgboost', 'xgboostreg',
})
_NATIVE_FIT_TIME_FRACTION = 0.9


@dataclass(frozen=True)
class _PipelineExecutionResult:
    output: Any
    computation_time: float
    fitted_operations: tuple
    parameters: tuple


class Pipeline(GraphDelegate, Serializable):
    """Base class used for composite model structure definition

    Args:
        nodes: :obj:`PipelineNode` object(s)
    """

    def __init__(self, nodes: Union[PipelineNode, Sequence[PipelineNode]] = ()):
        super().__init__(nodes, _graph_nodes_to_pipeline_nodes)

        self.computation_time = None
        self.log = default_log(self)

    def fit_from_scratch(self, tensor_data: TensorData = None):
        """[Obsolete] Method used for training the pipeline without using saved information

        Args:
            input_data: data used for operation training
        """

        # Clean all saved states and fit all operations
        self.unfit()
        self.fit(tensor_data)

    def _postprocess(
        self,
        result: TensorData,
        output_mode: Union[OutputModeEnum, str] = OutputModeEnum.AUTO,
    ) -> TensorData:
        """
        Postprocesses output of the model

        Args:
            result: model prediction as ``TensorData``
            output_mode: desired form of output for operations

        Returns:
            TensorData: postprocessed ``result`` parameter
        """
        postprocess_plan = build_pipeline_postprocess_plan(
            output_mode, result.task.task_type)
        if postprocess_plan.should_restore_inverse_target_encoding:
            result.predict = ObligatoryService.inverse_transform_target(
                result.predict, result.trace_uuid, result.preparation_state)
        if postprocess_plan.should_flatten_prediction and result.predict is not None:
            result.predict = result.predict.ravel()
        return result

    def fit(self,
            tensor_data: TensorData,
            time_constraint: Optional[timedelta] = None,
            n_jobs: int = 1,
            predictions_cache: Optional[PredictionsCache] = None,
            fold_id: Optional[int] = None) -> TensorData:
        self.replace_n_jobs_in_nodes(n_jobs)

        copied_tensor_data = deepcopy(tensor_data)
        copied_tensor_data = self._assign_data_to_nodes(copied_tensor_data)

        update_computation_time = not self.root_node.fitted_operation or self.computation_time is None
        result = self._run_execution(
            lambda graph, cache: graph.root_node.fit(
                copied_tensor_data, predictions_cache=cache, fold_id=fold_id),
            time_constraint=time_constraint,
            predictions_cache=predictions_cache,
        )
        if time_constraint is not None:
            for node, fitted, params in zip(self.nodes, result.fitted_operations, result.parameters):
                node.fitted_operation = fitted
                node.parameters = params
        if update_computation_time:
            self.computation_time = result.computation_time
        return result.output

    def cross_fit(self,
                  tensor_data: TensorData,
                  cv_folds: int,
                  output_modes: Sequence[str] = ('default',),
                  time_constraint: Optional[timedelta] = None,
                  n_jobs: int = 1,
                  random_seed: int = 42,
                  *, on_result: Optional[Callable[['Pipeline', CrossFitResult], Any]] = None) -> Any:
        """Build OOF predictions for evaluation without fitting this pipeline for inference.

        Return CrossFitResult, or the value returned by ``on_result(pipeline, result)``.
        The optional result consumer runs inside the same time limit, so an evaluator
        can include scoring in its total budget. No fitted fold models are published.
        Final training still uses ``fit``.

        ``computation_time`` is the cross-fitting time per fold, i.e. the cost of
        one pipeline fit as in hold-out/CV evaluation. Metrics see the same value
        that is published; scoring time is not included.
        """
        def cross_fit_owned_graph(graph, _cache):
            with Timer() as timer:
                executor = PipelineOOFExecutor(graph, tensor_data, cv_folds, n_jobs=n_jobs, random_seed=random_seed)
                outputs = executor.predict_oof_modes(output_modes) if output_modes else {}
                result = CrossFitResult(tensor_data, outputs)
            # Like ordinary fit, expose training time before consumers calculate metrics.
            graph.computation_time = round(timer.minutes_from_start / cv_folds, 3)
            output = result if on_result is None else on_result(graph, result)
            return output, graph.computation_time

        output, self.computation_time = self._run_execution(
            cross_fit_owned_graph, time_constraint=time_constraint).output
        return output

    def _run_execution(self, execute: Callable, time_constraint: Optional[timedelta] = None,
                       predictions_cache: Optional[PredictionsCache] = None) -> _PipelineExecutionResult:
        """Run one algorithm with the same timing and timeout ownership contract.

        Timed work owns a graph copy and pending cache writes. A native call can
        finish after timeout, but its fitted state cannot reach the caller's graph.
        Untimed work preserves the existing in-place pipeline fit behavior.
        """
        seconds = None if time_constraint is None else time_constraint.total_seconds()
        if seconds is not None and seconds <= 0:
            raise ValueError('pipeline time limit must be positive')
        deadline = None if seconds is None else monotonic() + seconds
        worker = self if deadline is None else deepcopy(self)
        session = (PredictionCacheSession(predictions_cache)
                   if deadline is not None and predictions_cache is not None else None)

        def run():
            try:
                with Timer() as timer:
                    output = execute(worker, session if session is not None else predictions_cache)
                return _PipelineExecutionResult(
                    output, round(timer.minutes_from_start, 3),
                    tuple(node.fitted_operation for node in worker.nodes),
                    tuple(deepcopy(node.parameters) for node in worker.nodes),
                )
            finally:
                if deadline is not None:
                    worker.unfit()

        message = f'Pipeline execution exceeded its time constraint ({seconds} seconds)'
        try:
            if deadline is None:
                result = run()
            else:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(message)
                try:
                    result = func_timeout.func_timeout(remaining, copy_context().run, args=(run,))
                except func_timeout.FunctionTimedOut:
                    raise TimeoutError(message) from None
                # Also reject a native call that returned late before the timeout
                # wrapper could interrupt it. Never publish its state or cache.
                if monotonic() >= deadline:
                    raise TimeoutError(message)
            if session is not None:
                session.commit()
            return result
        finally:
            if session is not None:
                session.close()

    def _set_default_native_fit_time_limits(self, time_constraint: timedelta) -> list:
        """Bound native boosting fits that otherwise ignore Python timeouts.

        ``func_timeout`` remains the pipeline-level guard, while native
        callbacks let XGBoost, LightGBM and CatBoost stop cleanly inside their
        compiled training loops. Ten percent of the pipeline allowance is kept
        for non-booster nodes and train prediction. The remaining time is split
        between boosting nodes, and an explicit ``fit_time_limit`` is preserved.

        Returns the nodes changed by this method together with their original
        parameters so the caller can restore them after the fit.
        """
        total_seconds = time_constraint.total_seconds()
        if total_seconds <= 0:
            return []

        boosting_nodes = [
            node for node in self.nodes
            if node.operation.operation_type.split('/', 1)[0]
            in _NATIVE_TIME_LIMITED_OPERATIONS
        ]
        if not boosting_nodes:
            return []

        per_node_seconds = max(
            0.1,
            total_seconds * _NATIVE_FIT_TIME_FRACTION / len(boosting_nodes),
        )
        updated_nodes = []
        for node in boosting_nodes:
            parameters = dict(node.parameters or {})
            if parameters.get('fit_time_limit') is not None:
                continue
            updated_nodes.append((node, parameters))
            node.parameters = {**parameters, 'fit_time_limit': per_node_seconds}
        return updated_nodes

    @property
    def is_fitted(self) -> bool:
        """Property showing whether pipeline is fitted

        Returns:
            flag showing if all the pipeline nodes are already fitted
        """

        return all(node.fitted_operation is not None for node in self.nodes)

    def unfit(self, mode='all'):
        """Removes fitted operations for chosen type of nodes.

        Args:
            mode: the name of mode

                .. details:: possible ``mode`` options:

                        - ``all`` -> (default) All models will be unfitted
                        - ``data_operations`` -> All data operations will be unfitted
        """

        for node in self.nodes:
            if mode == 'all' or (mode == 'data_operations' and isinstance(node.content['name'], DataOperation)):
                node.unfit()

    def try_load_from_cache(
            self,
            operations_cache: Optional[OperationsCache] = None,
            fold_id: Optional[int] = None):
        """
        Tries to load pipeline nodes if ``cache`` is provided

        Args:
            operations_cache: pipeline nodes cacher
            fold_id: optional part of the cache item UID
               (can be used to specify the number of CV fold)
        """

        if operations_cache is not None:
            operations_cache.try_load_into_pipeline(self, fold_id)

    def predict(self,
                tensor_data: TensorData,
                output_mode: Union[OutputModeEnum, str] = OutputModeEnum.AUTO,
                predictions_cache: Optional[PredictionsCache] = None,
                fold_id: Optional[int] = None) -> TensorData:
        validate_pipeline_is_fitted(self.is_fitted)

        modes = resolve_pipeline_predict_modes(
            output_mode, tensor_data.task.task_type)

        copied_tensor_data = deepcopy(tensor_data)

        copied_tensor_data = self._assign_data_to_nodes(copied_tensor_data)
        result = self.root_node.predict(
            tensor_data=copied_tensor_data,
            output_mode=modes.operation_output_mode,
            predictions_cache=predictions_cache,
            fold_id=fold_id,
        )
        result = self._postprocess(result, modes.pipeline_output_mode)
        return result

    def save(self, path: str = None, create_subdir: bool = True, is_datetime_in_path: bool = False) -> Tuple[str, dict]:
        """
        Saves the pipeline to JSON representation with pickled fitted operations

        Args:
            path: custom path to dir where to save JSON or name of json file where to save pipeline.
            If only file name is specified, then absolute path to this file will be created.
            create_subdir: if True -- create one more dir in the last dir
                           if False -- save to the last dir in specified path
            is_datetime_in_path: is it required to add the datetime timestamp to the path

        Returns:
            Tuple[str, dict]: :obj:`JSON representation of the pipeline structure`,
            :obj:`dict of paths to fitted models`
        """

        template = PipelineTemplate(self)
        json_object, dict_fitted_operations = template.export_pipeline(path, root_node=self.root_node,
                                                                       create_subdir=create_subdir,
                                                                       is_datetime_in_path=is_datetime_in_path)
        return json_object, dict_fitted_operations

    def load(self, source: Union[str, dict], dict_fitted_operations: Optional[dict] = None):
        """Loads the pipeline ``JSON`` representation with pickled fitted operations.

        Args:
            source: where to load the pipeline from
            dict_fitted_operations: dictionary of the fitted operations
        """

        self.nodes: Optional[List[PipelineNode]] = []
        template = PipelineTemplate(self)
        template.import_pipeline(source, dict_fitted_operations)
        return self

    @property
    def root_node(self) -> Optional[PipelineNode]:
        """Finds pipelines sink-node

        Returns:
            the final predictor-node
        """
        if not self.nodes:
            return None
        root = [node for node in self.nodes
                if not any(self.node_children(node))]
        if len(root) > 1:
            # A ValueError lets the graph verifier reject a mutated multi-root graph instead of crashing the search
            raise ValueError(f'{ERROR_PREFIX} More than 1 root_nodes in pipeline')
        return root[0]

    @property
    def primary_nodes(self) -> List[PipelineNode]:
        """Finds pipeline's primary nodes

        Returns:
            list of primary nodes
        """
        if not self.nodes:
            return []
        primary_nodes = [node for node in self.nodes
                         if node.is_primary]
        return primary_nodes

    @property
    def nodes(self) -> List[PipelineNode]:
        return self.operator.nodes

    @nodes.setter
    def nodes(self, new_nodes: List[PipelineNode]) -> None:
        self.operator.nodes = new_nodes

    def pipeline_for_side_task(self, task_type: TaskTypesEnum) -> 'Pipeline':
        """Returns pipeline formed from the last node solving the given problem and all its parents

        Args:
            task_type: task type of the last node to search for

        Returns:
            pipeline formed from the last node solving the given problem and all of its parents
        """

        max_distance = 0
        side_root_node = None
        for node in self.nodes:
            if (task_type in node.operation.acceptable_task_types and
                    isinstance(node.operation, Model) and
                    distance_to_primary_level(node) >= max_distance):
                side_root_node = node
                max_distance = distance_to_primary_level(node)

        pipeline = Pipeline(side_root_node)
        return pipeline

    def _assign_data_to_nodes(self, input_data: Union[InputData, MultiModalData, TensorData]
                              ) -> Optional[Union[InputData, TensorData]]:
        """In case of provided ``input_data`` is of type :class:`MultiModalData`
        assigns :attr:`PipelineNode.node_data` from the ``input_data`` if ``PipelineNode.nodes_from`` is None

        Args:
            input_data: data to assign to :attr:`PipelineNode.node_data`

        Returns:
            ``None`` in case of :class:`MultiModalData` and ``input_data`` otherwise
        """

        if isinstance(input_data, MultiModalData):
            for node in (n for n in self.nodes if (isinstance(n, PipelineNode) and n.is_primary)):
                if node.operation.operation_type in input_data:
                    node.node_data = input_data[node.operation.operation_type]
                    node.direct_set = True
                else:
                    raise ValueError(f'No data for primary node {node}')
            return None
        return input_data

    def print_structure(self):
        """ Prints structure of the pipeline
        """

        print(
            'Pipeline structure:',
            graph_structure(self),
            sep='\n'
        )

    def replace_n_jobs_in_nodes(self, n_jobs: int):
        """
        Changes number of jobs for nodes

        :param n_jobs: required number of the jobs to assign to the nodes
        """
        for node in self.nodes:
            replaced = {param: n_jobs for param in ('n_jobs', 'num_threads') if param in node.parameters}
            if replaced:
                # The setter keeps the parameters read by fit consistent with the node content.
                node.parameters = {**node.parameters, **replaced}

    @copy_doc(Graph.show)
    def show(self, save_path: Optional[Union[PathLike, str]] = None, engine: Optional[str] = None,
             node_color: Optional[NodeColorType] = None, dpi: Optional[int] = None,
             node_size_scale: Optional[float] = None, font_size_scale: Optional[float] = None,
             edge_curvature_scale: Optional[float] = None,
             nodes_labels: Dict[int, str] = None, edges_labels: Dict[int, str] = None):
        PipelineVisualizer(self).visualise(save_path=save_path, engine=engine, node_color=node_color,
                                           dpi=dpi, node_size_scale=node_size_scale, font_size_scale=font_size_scale,
                                           nodes_labels=nodes_labels, edges_labels=edges_labels)


def _graph_nodes_to_pipeline_nodes(operator: LinkedGraph, nodes: Sequence[PipelineNode]):
    """
    Method to update nodes type after performing some action on the pipeline
        via GraphOperator, if any of them are of GraphNode type

    Args:
        nodes: :obj:`PipelineNode` object(s)
    """

    for node in nodes:
        if not isinstance(node, GraphNode):
            continue
        if not node.nodes_from and not operator.node_children(node) and node != operator.root_node:
            operator.nodes.remove(node)
