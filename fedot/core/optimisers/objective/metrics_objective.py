from typing import Union, Iterable

from golem.core.optimisers.objective import Objective
from golem.core.optimisers.objective.objective import to_fitness
from golem.utilities.data_structures import ensure_wrapped_in_sequence

from fedot.core.composer.metrics import QualityMetric
from fedot.core.optimisers.schemas import validate_registered_metric
from fedot.core.repository.metrics_repository import MetricIDType, MetricsRepository, ComplexityMetricsEnum


class MetricsObjective(Objective):
    def __init__(self,
                 metrics: Union[MetricIDType, Iterable[MetricIDType]],
                 is_multi_objective: bool = False):
        quality_metrics = {}
        complexity_metrics = {}

        for metric in ensure_wrapped_in_sequence(metrics):
            if callable(metric):
                metric_id = str(metric)
                quality_metrics[metric_id] = metric
            else:
                metric_func = MetricsRepository.get_metric(metric)
                if metric_func:
                    if ComplexityMetricsEnum.has_value(metric):
                        complexity_metrics[metric] = metric_func
                    else:
                        quality_metrics[metric] = metric_func
                else:
                    validate_registered_metric(metric)

        super().__init__(quality_metrics, complexity_metrics, is_multi_objective)

    def evaluate_strict(self, graph, *, prediction_source=None, **metrics_kwargs):
        """Score every metric once; its prediction source never owns fitting."""
        source = graph if prediction_source is None else prediction_source
        values = []
        for _, metric in self.metrics:
            metric_class = getattr(metric, '__self__', None)
            if isinstance(metric_class, type) and issubclass(metric_class, QualityMetric):
                value = metric(graph, prediction_source=source, **metrics_kwargs)
            else:
                value = metric(graph, **metrics_kwargs)
            values.append(value)
        return to_fitness(tuple(values), self.is_multi_objective)
