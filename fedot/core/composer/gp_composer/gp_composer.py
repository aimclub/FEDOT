import csv
import os
from datetime import datetime
from typing import Collection, Optional, Sequence, Tuple, Union
from uuid import uuid4

from golem.core.log import is_test_session
from golem.core.optimisers.graph import OptGraph
from golem.core.optimisers.optimizer import GraphOptimizer

from fedot.core.caching.operations_cache import OperationsCache
from fedot.core.caching.predictions_cache import PredictionsCache
from fedot.core.composer.composer import Composer
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode
from fedot.core.composer.schemas import validate_parallelization_mode
from fedot.core.utils import default_fedot_data_dir
from fedot.core.optimisers.objective.data_source_context import (
    ComposerDataSourceMode, ComposerTensorDataSourceContext,
)
from fedot.core.optimisers.objective.data_source_context import build_internal_composer_tensor_data_source_context
from fedot.core.data.tensor_data import TensorData
from fedot.core.optimisers.evaluation_hooks import (
    EvaluationRequest, EvolutionHooks, configure_golem_evaluation, evaluation_session,
)


class GPComposer(Composer):
    """
    Genetic programming based composer

    :param optimizer: optimizer generated in ComposerBuilder.
    :param composer_requirements: requirements for composition process.
    :param operations_cache: Cache manager for fitted models, optional.
    :param predictions_cache: Cache manager for fit/predict node's predictions, optional.
    """
    # TODO @romankuklo: refactor with new caching system

    def __init__(self, optimizer: GraphOptimizer,
                 composer_requirements: PipelineComposerRequirements,
                 operations_cache: Optional[OperationsCache] = None,
                 predictions_cache: Optional[PredictionsCache] = None, *,
                 evolution_hooks: Optional[EvolutionHooks] = None):
        super().__init__(optimizer, composer_requirements)
        self.composer_requirements = composer_requirements
        self.operations_cache: Optional[OperationsCache] = operations_cache
        self.predictions_cache: Optional[PredictionsCache] = predictions_cache
        self.evolution_hooks = evolution_hooks or EvolutionHooks()

        self.best_models: Collection[Pipeline] = ()

    def compose_pipeline(
        self,
        data: Union[TensorData, ComposerTensorDataSourceContext],
        data_source_context: Optional[ComposerTensorDataSourceContext] = None,
    ):
        """Concrete Composer facade for the current TensorData boundary."""
        if isinstance(data, TensorData):
            train_data = data
            data_source_context = data_source_context or build_internal_composer_tensor_data_source_context(
                data, self.composer_requirements.cv_folds, self.composer_requirements.random_seed)
        else:
            train_data = None
            data_source_context = data
        if not isinstance(data_source_context, ComposerTensorDataSourceContext):
            raise TypeError('compose_pipeline requires TensorData or ComposerTensorDataSourceContext')
        return self.compose_pipeline_with_tensor_data(data_source_context, train_data=train_data)

    def compose_pipeline_with_tensor_data(
        self,
        data_source_context: ComposerTensorDataSourceContext,
        train_data: Optional[TensorData] = None,
    ) -> Union[Pipeline, Sequence[Pipeline]]:
        parallelization_mode = validate_parallelization_mode(
            self.composer_requirements.parallelization_mode)
        if parallelization_mode == 'populational':
            n_jobs_for_evaluation = 1
        else:
            n_jobs_for_evaluation = self.composer_requirements.n_jobs

        if (self.composer_requirements.evaluation_mode is PipelineEvaluationMode.oof
                and data_source_context.mode is ComposerDataSourceMode.external_holdout):
            raise ValueError("evaluation_mode='oof' cross-fits the training data and cannot use "
                             'external validation data')

        # Define objective function
        hooks = self.evolution_hooks
        configure_golem_evaluation(self.optimizer, hooks)
        objective_evaluator = hooks.evaluator_factory(EvaluationRequest(
            objective=self.optimizer.objective,
            data_producer=data_source_context.data_producer,
            time_constraint=self.composer_requirements.max_graph_fit_time,
            evaluation_time_constraint=self.composer_requirements.evaluation_time_constraint,
            operations_cache=self.operations_cache,
            predictions_cache=self.predictions_cache,
            validation_blocks=data_source_context.validation_blocks,
            eval_n_jobs=n_jobs_for_evaluation,
            retry_policy=hooks.retry_policy, validator=hooks.validator,
            expected_folds=hooks.expected_folds, cache_namespace=hooks.cache_namespace,
            evaluation_mode=self.composer_requirements.evaluation_mode,
            tensor_data=train_data, cv_folds=self.composer_requirements.cv_folds,
            random_seed=self.composer_requirements.random_seed))
        objective_function = objective_evaluator.evaluate

        # Define callback for computing intermediate metrics if needed
        if self.composer_requirements.collect_intermediate_metric:
            self.optimizer.set_evaluation_callback(
                objective_evaluator.evaluate_intermediate_metrics)

        # Finally, run optimization process
        try:
            with evaluation_session(self.optimizer, objective_evaluator, self.composer_requirements):
                opt_result = self.optimizer.optimise(objective_function)
        finally:
            objective_evaluator.clear_results()

        best_model, self.best_models = self._convert_opt_results_to_pipeline(
            opt_result)
        self.log.info('GP composition finished')

        # TODO @romankuklo: refactor this with new caching system
        # if is_test_session() and self.predictions_cache is not None:
        #     self._save_predictions_cache()

        return best_model

    def _convert_opt_results_to_pipeline(self, opt_result: Sequence[OptGraph]) -> Tuple[Optional[Pipeline],
                                                                                        Sequence[Pipeline]]:
        adapter = self.optimizer.graph_generation_params.adapter
        multi_objective = self.optimizer.objective.is_multi_objective
        best_pipelines = [adapter.restore(graph) for graph in opt_result]
        if not best_pipelines:
            return None, []
        chosen_best_pipeline = best_pipelines if multi_objective else best_pipelines[0]
        return chosen_best_pipeline, best_pipelines

    # TODO @romankuklo: refactor this with new caching system
    # def _save_predictions_cache(self):
    #     """
    #     Saves predictions cache effectiveness and usage statistics to a CSV file.
    #     """
    #     if not self.predictions_cache._db.use_stats:
    #         return

    #     timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    #     uuid = uuid4()
    #     directory = os.path.join(
    #         f"{str(default_fedot_data_dir())}", "saved_cache_effectiveness")
    #     os.makedirs(directory, exist_ok=True)

    #     predictions_file_path = os.path.join(
    #         directory, f"{timestamp}_predictions_{str(uuid)}.csv")

    #     # Write predictions cache data
    #     with open(predictions_file_path, "w", newline="") as f:
    #         # Write effectiveness ratio
    #         writer = csv.DictWriter(
    #             f, self.predictions_cache.effectiveness_ratio.keys())
    #         writer.writeheader()
    #         writer.writerow(self.predictions_cache.effectiveness_ratio)

    #         # Write usage statistics
    #         stats_writer = csv.writer(f)
    #         stats_writer.writerows(self.predictions_cache._db.retrieve_stats())
