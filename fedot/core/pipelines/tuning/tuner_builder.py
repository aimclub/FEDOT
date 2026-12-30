from datetime import timedelta
from typing import Iterable, Sequence, Type, Union

import numpy as np

try:
    from golem.core.tuning.iopt_tuner import IOptTuner
except ModuleNotFoundError:
    print('IOpt tuner not installed')
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from golem.core.tuning.optuna_tuner import OptunaTuner
from golem.core.tuning.simultaneous import SimultaneousTuner
from golem.core.tuning.tuner_interface import BaseTuner
from golem.utilities.data_structures import ensure_wrapped_in_sequence

from fedot.core.constants import DEFAULT_TUNING_ITERATIONS_NUMBER
from fedot.core.data.tensor_data import TensorData
from fedot.core.optimisers.evaluation_hooks import EvaluationRequest, build_evaluator
from fedot.core.optimisers.objective.data_source_context import build_evaluation_data_splitter
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.schemas import validate_multi_objective_tuner
from fedot.core.pipelines.adapters import PipelineAdapter
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
from fedot.core.pipelines.pipeline_composer_requirements_rules import (
    PipelineEvaluationMode, resolve_pipeline_evaluation_mode,
)
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
from fedot.core.repository.metrics_repository import MetricIDType, MetricsEnum
from fedot.core.repository.tasks import Task
from fedot.utilities.define_metric_by_task import MetricByTask


class TunerBuilder:
    def __init__(self, task: Task):
        self.tuner_class = SimultaneousTuner
        self.cv_folds = None
        self.validation_blocks = None
        self.random_seed = 42
        self.evaluation_mode = PipelineEvaluationMode.default
        self.n_jobs = -1
        self.metric: Sequence[MetricsEnum] = MetricByTask.get_default_quality_metrics(
            task.task_type)
        self.iterations = DEFAULT_TUNING_ITERATIONS_NUMBER
        self.early_stopping_rounds = None
        self.timeout = timedelta(minutes=5)
        self.search_space = PipelineSearchSpace()
        self.eval_time_constraint = None
        self.evaluation_time_constraint = None
        self.additional_params = {}
        self.adapter = PipelineAdapter()
        self.history = None

    def with_tuner(self, tuner: Type[BaseTuner]):
        self.tuner_class = tuner
        return self

    def with_requirements(self, requirements: PipelineComposerRequirements):
        self.cv_folds = requirements.cv_folds
        self.random_seed = requirements.random_seed
        self.evaluation_mode = requirements.evaluation_mode
        self.n_jobs = requirements.n_jobs
        return self

    def with_cv_folds(self, cv_folds: int):
        self.cv_folds = cv_folds
        return self

    def with_evaluation_mode(self, evaluation_mode: Union[PipelineEvaluationMode, str]):
        """Evaluate tuning candidates like the composer: data split or out-of-fold (requires cv_folds)."""
        self.evaluation_mode = resolve_pipeline_evaluation_mode(evaluation_mode)
        return self

    def with_random_seed(self, random_seed: int):
        """Seed of the validation split; use the composer's seed to tune on the same folds."""
        self.random_seed = random_seed
        return self

    def with_validation_blocks(self, validation_blocks: int):
        self.validation_blocks = validation_blocks
        return self

    def with_n_jobs(self, n_jobs: int):
        self.n_jobs = n_jobs
        return self

    def with_metric(self, metrics: Union[MetricIDType, Iterable[MetricIDType]]):
        self.metric = ensure_wrapped_in_sequence(metrics)
        return self

    def with_iterations(self, iterations: int):
        self.iterations = iterations
        return self

    def with_early_stopping_rounds(self, early_stopping_rounds: int):
        self.early_stopping_rounds = early_stopping_rounds
        return self

    def with_timeout(self, timeout: Union[timedelta, float]):
        if timeout in [-1, None]:
            self.timeout = None
        else:
            if isinstance(timeout, timedelta):
                self.timeout = timeout
            elif isinstance(timeout, float):
                self.timeout = timedelta(minutes=timeout)
        return self

    def with_eval_time_constraint(self, eval_time_constraint: Union[timedelta, int, float]):
        self.eval_time_constraint = eval_time_constraint
        return self

    def with_evaluation_time_constraint(self, evaluation_time_constraint: timedelta):
        """Limit the duration of an entire tuning trial (all CV folds or the OOF run), not each fold."""
        self.evaluation_time_constraint = evaluation_time_constraint
        return self

    def with_search_space(self, search_space: PipelineSearchSpace):
        self.search_space = search_space
        return self

    def with_adapter(self, adapter):
        self.adapter = adapter
        return self

    def with_additional_params(self, **parameters):
        self.additional_params.update(parameters)
        return self

    def with_history(self, history: OptHistory):
        self.history = history
        return self

    def _build_tuner(self, data_producer, validation_blocks: int, tensor_data: TensorData) -> BaseTuner:
        validate_multi_objective_tuner(self.tuner_class, len(self.metric))
        if len(self.metric) > 1:
            if self.tuner_class in [OptunaTuner, IOptTuner]:
                self.additional_params.update(
                    {'objectives_number': len(self.metric)})
        objective = MetricsObjective(
            self.metric, is_multi_objective=len(self.metric) > 1)
        # The composer's evaluator factory: the same mode, folds and seed score candidates.
        objective_evaluate = build_evaluator(EvaluationRequest(
            objective,
            data_producer,
            time_constraint=self.eval_time_constraint,
            evaluation_time_constraint=self.evaluation_time_constraint,
            eval_n_jobs=self.n_jobs,  # because tuners are not parallelized
            validation_blocks=validation_blocks,
            evaluation_mode=self.evaluation_mode,
            tensor_data=tensor_data,
            cv_folds=self.cv_folds,
            random_seed=self.random_seed,
        ))
        tuner = self.tuner_class(objective_evaluate=objective_evaluate,
                                 adapter=self.adapter,
                                 iterations=self.iterations,
                                 early_stopping_rounds=self.early_stopping_rounds,
                                 timeout=self.timeout,
                                 search_space=self.search_space,
                                 n_jobs=self.n_jobs,
                                 history=self.history,
                                 **self.additional_params)
        return tuner

    def build(self, tensor_data: TensorData) -> BaseTuner:
        if self.tuner_class is IOptTuner and not hasattr(np, 'infty'):
            # iOpt 0.2.22 still uses the alias removed in NumPy 2.0.
            np.infty = np.inf
        if self.evaluation_mode is PipelineEvaluationMode.oof:
            return self._build_tuner(None, None, tensor_data)
        data_splitter = build_evaluation_data_splitter(self.cv_folds, validation_blocks=self.validation_blocks,
                                                       random_seed=self.random_seed)
        data_producer = data_splitter.build(tensor_data)
        return self._build_tuner(data_producer, data_splitter.validation_blocks, tensor_data)
