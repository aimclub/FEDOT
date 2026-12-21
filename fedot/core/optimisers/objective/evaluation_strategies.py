"""Execution differences behind the shared candidate evaluation lifecycle."""
from dataclasses import dataclass
from typing import Dict, Protocol

from fedot.core.caching.evaluation_context import tensor_data_identity
from fedot.core.caching.normalization import stable_hash
from fedot.core.composer.metrics import ComplexityMetric, QualityMetric
from fedot.core.data.tensor_data import TensorData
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
class FoldEvaluationCase(EvaluationCase):
    train_data: TensorData


class EvaluationStrategy(Protocol):
    def cases(self, evaluator, candidate_id: str) -> tuple[EvaluationCase, ...]:
        ...

    def execute(self, evaluator, graph, case: EvaluationCase, score, prediction_cache):
        """Prepare predictions and invoke the shared score within the execution budget."""
        ...


class FoldEvaluationStrategy:
    """One ordinary pipeline fit per pair supplied by holdout or CV."""

    def cases(self, evaluator, candidate_id):
        folds = tuple(evaluator._data_producer())
        contexts = evaluator._build_fold_contexts(folds, candidate_id)
        return tuple(FoldEvaluationCase(test, context.key, train)
                     for (train, test), context in zip(folds, contexts))

    def execute(self, evaluator, graph, case, score, prediction_cache):
        prepared = evaluator.prepare_graph(
            graph, case.train_data, case.cache_key, evaluator._eval_n_jobs,
            prediction_cache=prediction_cache)
        return score(prepared, case.reference_data, prepared)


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

    def execute(self, evaluator, graph, case, score, prediction_cache):
        output_modes = self._output_modes(evaluator._objective)

        def score_result(worker, result):
            return score(worker, result.reference, OOFPredictionSource(result.predictions))

        budget = None if evaluator._time_constraint is None else evaluator._time_constraint * self.cv_folds
        return graph.cross_fit(
            case.reference_data, self.cv_folds, output_modes=output_modes, time_constraint=budget,
            n_jobs=evaluator._eval_n_jobs, random_seed=self.random_seed, on_result=score_result)
