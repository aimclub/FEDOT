"""Execution differences behind the shared candidate evaluation lifecycle."""
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Callable, Dict, Optional, Protocol

from fedot.core.caching.evaluation_context import TensorDataCacheContext, preparation_identity, tensor_data_identity
from fedot.core.caching.normalization import stable_hash
from fedot.core.composer.metrics import ComplexityMetric, QualityMetric
from fedot.core.data.tensor_data import TensorData
from fedot.core.data.split.cv_folds import TensorDataFoldSource
from fedot.core.optimisers.objective.evaluation_contracts import bounded_time_constraint
from fedot.extensions.registry import registered_extensions_identity


class PredictionSource(Protocol):
    def predict(self, reference_data: TensorData, output_mode='default',
                predictions_cache=None, fold_id=None) -> TensorData:
        """Return predictions aligned with this evaluation's reference rows."""
        ...


@dataclass(frozen=True)
class EvaluationCase:
    reference_data: TensorData
    cache_key: str


@dataclass(frozen=True)
class FoldEvaluationCase:
    get_data: Callable[[], tuple[TensorData, TensorData]]
    cache_key: str


class EvaluationStrategy(Protocol):
    def cases(self, evaluator, candidate_id: str) -> tuple[EvaluationCase | FoldEvaluationCase, ...]:
        ...

    def execute(self, evaluator, graph, case: EvaluationCase | FoldEvaluationCase, score, prediction_cache,
                remaining: Optional[timedelta] = None):
        """Prepare predictions and invoke the shared score within the execution budget.

        ``remaining`` is what is left of the candidate's whole evaluation budget (``None``: unlimited).
        """
        ...


class FoldEvaluationStrategy:
    """One ordinary pipeline fit per pair supplied by holdout or CV."""

    def __init__(self, fold: Optional[int] = None):
        self.fold = fold

    def cases(self, evaluator, candidate_id):
        producer = evaluator._data_producer
        if isinstance(producer, TensorDataFoldSource):
            preparation_id = preparation_identity(producer.data)
            cases = []
            indices = range(len(producer.indices)) if self.fold is None else (self.fold,)
            for index in indices:
                context = TensorDataCacheContext(
                    data_id=producer.evaluation_data_version, preparation_id=preparation_id,
                    fold_id=index, candidate_id=candidate_id, namespace=evaluator.cache_namespace,
                    backend=f'{producer.data.device}/{producer.data.device}')
                cases.append(FoldEvaluationCase(partial(producer.get_fold, index), context.key))
            return tuple(cases)
        folds = tuple(evaluator._data_producer())
        contexts = evaluator._build_fold_contexts(folds, candidate_id)
        # Eager external producers use the same deferred-access contract.
        return tuple(FoldEvaluationCase(partial(tuple, (train, test)), context.key)
                     for (train, test), context in zip(folds, contexts))

    def execute(self, evaluator, graph, case, score, prediction_cache, remaining=None):
        train, reference = case.get_data()
        prepared = evaluator.prepare_graph(
            graph, train, case.cache_key, evaluator._eval_n_jobs,
            prediction_cache=prediction_cache,
            time_constraint=bounded_time_constraint(evaluator._time_constraint, remaining))
        return score(prepared, reference, prepared)


@dataclass(frozen=True)
class OOFPredictionSource:
    """Evaluation-only outputs; requesting another mode never starts training."""
    outputs: Dict[str, TensorData]

    def predict(self, reference_data, output_mode='default', predictions_cache=None, fold_id=None):
        return self.outputs[output_mode]


class OOFEvaluationStrategy:
    """One complete cross-fitting result, with no outer CV loop."""

    def __init__(self, tensor_data: TensorData, cv_folds: int, random_seed: int = 42):
        if not isinstance(tensor_data, TensorData):
            raise TypeError('tensor_data must be TensorData')
        if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
            raise ValueError('cv_folds must be an integer greater than one')
        self.tensor_data = tensor_data
        self.cv_folds = cv_folds
        self.random_seed = random_seed

    def cases(self, evaluator, candidate_id):
        key = stable_hash((
            'oof', evaluator.cache_namespace, candidate_id, tensor_data_identity(self.tensor_data),
            self.cv_folds, self.random_seed, registered_extensions_identity(),
        ))
        return (EvaluationCase(self.tensor_data, key),)

    @staticmethod
    def _output_modes(objective):
        modes = []
        for _, metric in objective.metrics:
            metric_class = getattr(metric, '__self__', None)
            if isinstance(metric_class, type) and issubclass(metric_class, QualityMetric):
                modes.append(metric_class.output_mode)
            elif not (isinstance(metric_class, type) and issubclass(metric_class, ComplexityMetric)):
                raise ValueError('OOF pipeline evaluation supports only FEDOT repository metrics.')
        return tuple(dict.fromkeys(modes))

    def execute(self, evaluator, graph, case, score, prediction_cache, remaining=None):
        output_modes = self._output_modes(evaluator._objective)

        def score_result(worker, result):
            return score(worker, result.reference, OOFPredictionSource(result.predictions))

        fits_budget = None if evaluator._time_constraint is None else evaluator._time_constraint * self.cv_folds
        budget = bounded_time_constraint(fits_budget, remaining)
        return graph.cross_fit(
            case.reference_data, self.cv_folds, output_modes=output_modes, time_constraint=budget,
            n_jobs=evaluator._eval_n_jobs, random_seed=self.random_seed, on_result=score_result)
