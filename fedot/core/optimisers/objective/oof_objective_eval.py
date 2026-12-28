"""Public OOF constructor over the common candidate evaluator."""
from datetime import timedelta
from typing import Optional

from golem.core.optimisers.objective.objective import Objective

from fedot.core.data.tensor_data import TensorData
from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluateWithTensorData
from fedot.core.optimisers.objective.evaluation_contracts import PipelineValidator, RetryPolicy, validate_pipeline
from fedot.core.optimisers.objective.evaluation_strategies import OOFEvaluationStrategy


class PipelineOOFObjectiveEvaluate(PipelineObjectiveEvaluateWithTensorData):
    """Use cross-fitting as one evaluation case, sharing retries, metrics and cleanup.

    Cross-fitting runs on TensorData through ``Pipeline.cross_fit``.
    Final pipeline fitting and inference are unaffected.
    """

    def __init__(self,
                 objective: Objective,
                 tensor_data: TensorData,
                 cv_folds: int,
                 time_constraint: Optional[timedelta] = None,
                 eval_n_jobs: int = 1,
                 random_seed: int = 42,
                 do_unfit: bool = True,
                 *,
                 retry_policy: RetryPolicy = RetryPolicy(),
                 validator: PipelineValidator = validate_pipeline,
                 cache_namespace: str = 'fedot-evaluation-v1',
                 result_cache_size: int = 256,
                 evaluation_time_constraint: Optional[timedelta] = None):
        super().__init__(
            objective, data_producer=None, time_constraint=time_constraint,
            eval_n_jobs=eval_n_jobs, do_unfit=do_unfit, retry_policy=retry_policy,
            validator=validator, expected_folds=1, cache_namespace=cache_namespace,
            result_cache_size=result_cache_size,
            evaluation_time_constraint=evaluation_time_constraint,
            evaluation_strategy=OOFEvaluationStrategy(tensor_data, cv_folds, random_seed))

    @property
    def tensor_data(self):
        return self._evaluation_strategy.tensor_data
