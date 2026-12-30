from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

from fedot.core.repository.tasks import TaskTypesEnum


@dataclass(frozen=True)
class NormalizedFeatures:
    features: Any
    shared_index: Optional[Any]


@dataclass(frozen=True)
class PredictionPlan:
    output_mode: Optional[str]
    use_in_sample_forecast: bool
    flatten_prediction: bool
    horizon: Optional[int]


@dataclass(frozen=True)
class StrategyResolution:
    strategy_factory: Any


@dataclass(frozen=True)
class TensorDataCreationRequest:
    backend_name: str
    spec_kwargs: dict


class DataDefinitionResolutionError(TypeError):
    pass


def normalize_features_for_definition(features: Any) -> NormalizedFeatures:
    if isinstance(features, dict) and 'idx' in features:
        normalized_features = dict(features)
        shared_index = normalized_features.pop('idx')
        return NormalizedFeatures(features=normalized_features, shared_index=shared_index)
    return NormalizedFeatures(features=features, shared_index=None)


def iter_shared_index_assignments(data: Any, shared_index: Optional[Any]) -> Tuple[Tuple[str, Any], ...]:
    if shared_index is None or not isinstance(data, dict):
        return tuple()
    return tuple((data_source_name, shared_index) for data_source_name in data)


def plan_prediction(task_type: TaskTypesEnum,
                    in_sample: bool,
                    validation_blocks: Optional[int],
                    forecast_length: Optional[int]) -> PredictionPlan:
    if task_type == TaskTypesEnum.classification:
        return PredictionPlan(
            output_mode='labels',
            use_in_sample_forecast=False,
            flatten_prediction=False,
            horizon=None,
        )

    if task_type == TaskTypesEnum.ts_forecasting and in_sample:
        blocks = validation_blocks or 1
        horizon = (forecast_length or 0) * blocks
        return PredictionPlan(
            output_mode=None,
            use_in_sample_forecast=True,
            flatten_prediction=False,
            horizon=horizon,
        )

    if task_type == TaskTypesEnum.ts_forecasting:
        return PredictionPlan(
            output_mode=None,
            use_in_sample_forecast=False,
            flatten_prediction=True,
            horizon=None,
        )

    return PredictionPlan(
        output_mode=None,
        use_in_sample_forecast=False,
        flatten_prediction=False,
        horizon=None,
    )


def resolve_strategy(features: Any, strategy_dispatch: Iterable[Tuple[type, Any]]) -> StrategyResolution:
    for source_type, strategy_factory in strategy_dispatch:
        if isinstance(features, source_type):
            return StrategyResolution(strategy_factory=strategy_factory)

    supported_sources = ', '.join(
        source_type.__name__ for source_type, _ in strategy_dispatch)
    raise DataDefinitionResolutionError(
        f'Unsupported features type: {type(features).__name__}. Supported types: {supported_sources}.'
    )


def check_prediction_data_preparation(train_trace_uuid: Optional[str], test_trace_uuid: Optional[str]) -> None:
    """Prediction data must be prepared with the training encodings, otherwise predictions are silently wrong."""
    if test_trace_uuid != train_trace_uuid:
        raise ValueError('Prediction data was prepared without the training data, so categories and labels may be '
                         'encoded differently. Pass raw features to predict, or build the data with '
                         'create_data(features, from_data=train_data).')
