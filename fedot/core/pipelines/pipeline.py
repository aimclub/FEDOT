import multiprocessing
import random
from contextlib import suppress
from copy import deepcopy
from datetime import timedelta
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import psutil
from joblib.externals import cloudpickle
from joblib.externals.loky.backend.context import get_context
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

from fedot.core.caching.operations_cache import OperationsCache
from fedot.core.caching.predictions_cache import PredictionsCache
from fedot.core.caching.preprocessing_cache import PreprocessingCache
from fedot.core.data.data import InputData, OutputData
from fedot.core.data.multi_modal import MultiModalData
from fedot.core.operations.data_operation import DataOperation
from fedot.core.operations.model import Model
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.template import PipelineTemplate
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.core.visualisation.pipeline_specific_visuals import PipelineVisualizer
from fedot.preprocessing.dummy_preprocessing import DummyPreprocessor
from fedot.preprocessing.preprocessing import DataPreprocessor
from fedot.utilities.composer_timer import fedot_composer_timer

ERROR_PREFIX = 'Invalid pipeline configuration:'

_NATIVE_TIME_LIMITED_OPERATIONS = frozenset({
    'catboost', 'catboostreg',
    'lgbm', 'lgbmreg',
    'xgboost', 'xgboostreg',
})
_NATIVE_FIT_TIME_FRACTION = 0.9


def _fit_worker(pipe, output, pipeline, data, cache, fold, random_states):
    with pipe:
        random.setstate(random_states[0])
        np.random.set_state(random_states[1])
        pipe.send_bytes(b'ready')
        try:
            prediction = pipeline._fit(input_data=data, predictions_cache=cache, fold_id=fold)
            nodes = [(node.fitted_operation, node.parameters, getattr(node, 'fit_time_in_seconds', None))
                     for node in pipeline.nodes]
            result = (None, prediction, pipeline.computation_time, nodes)
        except BaseException as error:
            result = (error, None, None, None)
        with output.open('wb') as stream:
            cloudpickle.dump(result, stream)
        pipe.send_bytes(b'done')
        # Keep descendants attached until the parent cleans up.
        with suppress(EOFError):
            pipe.recv_bytes()


def _stop_fit_worker(process):
    if process.is_alive():
        with suppress(psutil.NoSuchProcess):
            worker = psutil.Process(process.pid)
            try:
                for child in reversed(worker.children(recursive=True)):
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
            finally:
                worker.kill()
    process.join(5)
    if process.is_alive():
        raise RuntimeError('Pipeline fit worker did not stop')


class Pipeline(GraphDelegate, Serializable):
    """Base class used for composite model structure definition

    Args:
        nodes: :obj:`PipelineNode` object(s)
        use_input_preprocessing: whether to do input preprocessing or not, ``True`` by default.
    """

    def __init__(self, nodes: Union[PipelineNode, Sequence[PipelineNode]] = (), use_input_preprocessing: bool = True):
        super().__init__(nodes, _graph_nodes_to_pipeline_nodes)

        self.computation_time = None
        self.log = default_log(self)

        # Used externally, outside of this class
        self.use_input_preprocessing = use_input_preprocessing
        # Define data preprocessor
        self.preprocessor = DataPreprocessor() if use_input_preprocessing else DummyPreprocessor()

    def fit_from_scratch(self, input_data: Union[InputData, MultiModalData] = None):
        """[Obsolete] Method used for training the pipeline without using saved information

        Args:
            input_data: data used for operation training
        """

        # Clean all saved states and fit all operations
        self.unfit()
        self.fit(input_data)

    def _fit_with_time_limit(self,
                             input_data: Optional[InputData],
                             time: timedelta,
                             predictions_cache: Optional[PredictionsCache] = None,
                             fold_id: Optional[int] = None) -> OutputData:
        """Runs training process in all the pipeline nodes starting with root with time limit.

        Args:
            input_data: data used for operations training
            time: time constraint for operations fitting process (in minutes)

        Returns:
            OutputData: values predicted on the provided ``input_data``
        """

        seconds = time.total_seconds()
        if seconds <= 0:
            raise TimeoutError('Pipeline fit time budget is exhausted')

        # The pipe carries only status; the result is already on disk when
        # the parent sees "done", so it never has to read a partial payload.
        with TemporaryDirectory(prefix='fedot-fit-') as directory:
            output = Path(directory) / 'result'
            parent, child = multiprocessing.Pipe()
            with parent, child:
                process = get_context('loky').Process(
                    target=_fit_worker,
                    args=(child, output, self, input_data, predictions_cache, fold_id,
                          (random.getstate(), np.random.get_state())),
                )
                try:
                    process.start()
                    child.close()
                    if not parent.poll(60):
                        raise TimeoutError('Pipeline fit worker did not start')
                    parent.recv_bytes()
                    if not parent.poll(seconds):
                        raise TimeoutError('Pipeline fit time budget is exhausted')
                    parent.recv_bytes()
                except EOFError as error:
                    raise RuntimeError('Pipeline fit worker exited without a result') from error
                finally:
                    if process.pid is not None:
                        _stop_fit_worker(process)

            with output.open('rb') as stream:
                error, prediction, computation_time, nodes = cloudpickle.load(stream)

        if error is not None:
            raise error
        for node, (operation, parameters, fit_seconds) in zip(self.nodes, nodes):
            node.fitted_operation = operation
            node.parameters = parameters
            node.fit_time_in_seconds = fit_seconds
        self.computation_time = computation_time
        return prediction

    def _fit(self,
             input_data: Optional[InputData] = None,
             process_state_dict: dict = None,
             fitted_operations: list = None,
             predictions_cache: Optional[PredictionsCache] = None,
             fold_id: Optional[int] = None) -> Optional[OutputData]:
        """Runs training process in all the pipeline nodes starting with root

        Args:
            input_data: data used for operation training
            process_state_dict: dictionary used for saving required pipeline parameters
                (which were changed inside the process) in case of operations fit time control (when process created)
            fitted_operations: list used for saving fitted operations of pipeline nodes

        Returns:
            Optional[OutputData]: values predicted on the provided ``input_data`` or nothing
            in case of the time controlled call
        """

        with Timer() as t:
            computation_time_update = not self.root_node.fitted_operation or self.computation_time is None
            train_predicted = self.root_node.fit(
                input_data=input_data, predictions_cache=predictions_cache, fold_id=fold_id)
            if computation_time_update:
                self.computation_time = round(t.minutes_from_start, 3)

        if process_state_dict is None:
            return train_predicted
        else:
            process_state_dict['train_predicted'] = train_predicted
            process_state_dict['computation_time_in_seconds'] = self.computation_time
            for node in self.nodes:
                fitted_operations.append(node.fitted_operation)

    def _preprocess(self, input_data: Union[InputData, MultiModalData], *, is_fit_stage: bool = True) -> \
            Union[InputData, MultiModalData]:
        """
        Makes obligatory and optional (if needed) steps of data preprocessing

        Args:
            input_data: to be copied and preprocessed
            is_fit_stage: True when it's fitting stage

        Returns:
            preprocessed copy of the original data
        """
        copied_input_data = deepcopy(input_data)
        if is_fit_stage:
            copied_input_data = self.preprocessor.obligatory_prepare_for_fit(copied_input_data)
            # Make additional preprocessing if it is needed
            copied_input_data = self.preprocessor.optional_prepare_for_fit(pipeline=self, data=copied_input_data)
            copied_input_data = self.preprocessor.convert_indexes_for_fit(pipeline=self, data=copied_input_data)
            copied_input_data = self.preprocessor.reduce_memory_size(data=copied_input_data)
        else:
            copied_input_data = self.preprocessor.obligatory_prepare_for_predict(copied_input_data)
            # Make additional preprocessing if it is needed
            copied_input_data = self.preprocessor.optional_prepare_for_predict(pipeline=self, data=copied_input_data)
            copied_input_data = self.preprocessor.convert_indexes_for_predict(pipeline=self, data=copied_input_data)
            copied_input_data = self.preprocessor.update_indices_for_time_series(copied_input_data)
            copied_input_data = self.preprocessor.reduce_memory_size(data=copied_input_data)

        return copied_input_data

    def _postprocess(self, copied_input_data: Optional[InputData], result: OutputData,
                     output_mode: str = 'default') -> OutputData:
        """
        Postprocesses output of the model

        Args:
            copied_input_data: preprocessed copy of the original data
            result: output of the model
            output_mode: desired form of output for operations

        Returns:
            OutputData: postprocessed ``result`` parameter
        """
        result = self.preprocessor.restore_index(copied_input_data, result)
        # Prediction should be converted into source labels (if it is needed)
        if output_mode == 'labels':
            result.predict = self.preprocessor.apply_inverse_target_encoding(result.predict)
        return result

    def fit(self,
            input_data: Union[InputData, MultiModalData],
            time_constraint: Optional[timedelta] = None,
            n_jobs: int = 1,
            predictions_cache: Optional[PredictionsCache] = None,
            fold_id: Optional[int] = None) -> OutputData:
        """
        Runs training process in all the pipeline nodes starting with root

        Args:
            input_data: data used for operations training
            time_constraint: time constraint for operations fitting (in seconds)
            n_jobs: number of threads for nodes fitting

        Returns:
            OutputData: values predicted on the provided ``input_data``
        """
        self.replace_n_jobs_in_nodes(n_jobs)

        if isinstance(input_data, InputData) and input_data.supplementary_data.is_auto_preprocessed:
            copied_input_data = deepcopy(input_data)
        else:
            with fedot_composer_timer.launch_preprocessing():
                copied_input_data = self._preprocess(input_data)

        copied_input_data = self._assign_data_to_nodes(copied_input_data)

        temporarily_updated_nodes = []
        try:
            if time_constraint is None:
                train_predicted = self._fit(input_data=copied_input_data,
                                            predictions_cache=predictions_cache, fold_id=fold_id)
            else:
                temporarily_updated_nodes = self._set_default_native_fit_time_limits(time_constraint)
                train_predicted = self._fit_with_time_limit(
                    input_data=copied_input_data, time=time_constraint, predictions_cache=predictions_cache,
                    fold_id=fold_id)
        finally:
            # A caller-provided ``time_constraint`` belongs to this fit call,
            # not to the serialised pipeline. Explicit node limits are never
            # changed and automatically injected limits are removed afterwards.
            for node, original_parameters in temporarily_updated_nodes:
                node.parameters = original_parameters

        return train_predicted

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

    def unfit(self, mode='all', unfit_preprocessor: bool = True):
        """Removes fitted operations for chosen type of nodes.

        Args:
            mode: the name of mode

                .. details:: possible ``mode`` options:

                        - ``all`` -> (default) All models will be unfitted
                        - ``data_operations`` -> All data operations will be unfitted

            unfit_preprocessor: should we unfit preprocessor
        """

        for node in self.nodes:
            if mode == 'all' or (mode == 'data_operations' and isinstance(node.content['name'], DataOperation)):
                node.unfit()

        if unfit_preprocessor:
            self.unfit_preprocessor()

    def unfit_preprocessor(self):
        self.preprocessor = type(self.preprocessor)()

    def sync_preprocessing_mode(self, use_input_preprocessing: bool):
        """Synchronizes input preprocessing mode with the parent entities

            Args:
                use_input_preprocessing: whether to do input preprocessing or not.
        """

        if use_input_preprocessing != self.use_input_preprocessing:
            self.use_input_preprocessing = use_input_preprocessing
            self.preprocessor = DataPreprocessor() if use_input_preprocessing else DummyPreprocessor()

    def try_load_from_cache(
            self,
            operations_cache: Optional[OperationsCache] = None,
            preprocessing_cache: Optional[PreprocessingCache] = None,
            fold_id: Optional[int] = None):
        """
        Tries to load pipeline nodes if ``cache`` is provided

        Args:
            cache: pipeline nodes cacher
            fold_id: optional part of the cache item UID
               (can be used to specify the number of CV fold)

        Returns:
            bool: indicating if at least one node was loaded
        """

        if operations_cache is not None:
            operations_cache.try_load_into_pipeline(self, fold_id)
        if preprocessing_cache is not None:
            preprocessing_cache.try_load_preprocessor(self, fold_id)

    def predict(self,
                input_data: Union[InputData, MultiModalData],
                output_mode: str = 'default',
                predictions_cache: Optional[PredictionsCache] = None,
                fold_id: Optional[int] = None) -> OutputData:
        """Runs the predict process in all the pipeline nodes starting with root

        input_data: data for prediction
        output_mode: desired form of output for operations

            .. details:: possible ``output_mode`` options:

                - ``default`` -> (as is, default)
                - ``labels`` -> (numbers of classes - for classification)
                - ``probs`` -> (probabilities - for classification == default)
                - ``full_probs`` -> (return all probabilities - for binary classification)

        Returns:
            OutputData: values predicted on the provided ``input_data``
        """

        if not self.is_fitted:
            ex = 'Pipeline is not fitted yet'
            self.log.error(ex)
            raise ValueError(ex)

        if isinstance(input_data, InputData) and input_data.supplementary_data.is_auto_preprocessed:
            copied_input_data = deepcopy(input_data)
        else:
            # Make copy of the input data to avoid performing inplace operations
            copied_input_data = self._preprocess(input_data, is_fit_stage=False)

        copied_input_data = self._assign_data_to_nodes(copied_input_data)
        result = self.root_node.predict(input_data=copied_input_data,
                                        output_mode=output_mode, predictions_cache=predictions_cache, fold_id=fold_id)

        if input_data.task.task_type == TaskTypesEnum.ts_forecasting:
            result.predict = result.predict.ravel()

        result = self._postprocess(copied_input_data, result, output_mode)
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
        pipeline.preprocessor = self.preprocessor
        return pipeline

    def _assign_data_to_nodes(self, input_data: Union[InputData, MultiModalData]) -> Optional[InputData]:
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
            parameters = node.parameters
            updated_parameters = {
                **parameters,
                **{
                    param: n_jobs
                    for param in ['n_jobs', 'num_threads']
                    if param in parameters
                },
            }
            if updated_parameters != parameters:
                # Keep the public, serialisable parameters and the
                # OperationParameters instance used by Node.fit in sync.
                node.parameters = updated_parameters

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
