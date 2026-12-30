from copy import deepcopy

import numpy as np
import pytest
import torch

from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.data.tensor_data.tensor_data_creator import TensorDataCreator
from fedot.core.operations.strategies.data_operations.optional import OptionalPreprocessingStrategy
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.industrial.core.architecture.preprocessing.ts_optional_service import (
    OptionalTSService,
)
from fedot.preprocessing.service.optional_service import OptionalService
from fedot.preprocessing.service.tabular_optional_service import OptionalTabularService
from fedot.preprocessing.tools.preprocessor_types import (
    FilteringMethodEnum,
    ImagePreprocessingMethodEnum,
    ImputationMethodEnum,
    PreprocessingStepEnum,
    ScalingMethodEnum,
)
from fedot.validation.errors import FedotValidationError


def _train_features_with_nan() -> np.ndarray:
    return np.array(
        [
            [1.0, 2.0, 0.0],
            [4.0, np.nan, 1.0],
            [7.0, 8.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def train_td() -> TensorData:
    return TensorDataCreator.create(_train_features_with_nan(), backend_name='cpu', categorical_idx=[])


@pytest.fixture
def test_td(train_td) -> TensorData:
    features = np.array(
        [
            [10.0, np.nan, 0.0],
            [11.0, 12.0, 1.0],
        ],
        dtype=np.float32,
    )
    return TensorDataCreator.create(features[:, :2], backend_name='cpu', state=StateEnum.PREDICT,
                                    preparation_state=train_td.preparation_state)


@pytest.mark.unit
def test_fit_returns_fitted_tabular_service_with_default_strategy(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(use_cache=False),
    )

    fitted = strategy.fit(train_td)

    assert isinstance(fitted, OptionalTabularService)
    assert fitted.plan is not None
    assert fitted.fitted_handlers is not None
    assert len(fitted.plan.steps) == len(fitted.fitted_handlers)
    assert len(fitted.fitted_handlers) > 0


@pytest.mark.unit
def test_fit_selects_ts_service_for_time_series_data():
    train_td = TensorDataCreator.create(
        np.array(
            [
                [1.0, 10.0, 0.0],
                [2.0, np.nan, 1.0],
                [3.0, 30.0, 0.0],
            ],
            dtype=np.float32,
        ),
        backend_name='cpu',
        data_type='time_series',
    )
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(strategy={PreprocessingStepEnum.imputation: None}),
    )

    fitted = strategy.fit(train_td)

    assert isinstance(fitted, OptionalTSService)


@pytest.mark.unit
def test_fit_uses_explicit_strategy(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            strategy={
                PreprocessingStepEnum.imputation: [{
                    'method': ImputationMethodEnum.mean,
                    'features_idx': [1],
                    'step_args': None,
                }]
            },
            auto=False,
        ),
    )

    fitted = strategy.fit(train_td)

    assert len(fitted.plan.steps) == 1
    assert fitted.plan.steps[0].step == PreprocessingStepEnum.imputation
    assert fitted.plan.steps[0].method == ImputationMethodEnum.mean


@pytest.mark.unit
def test_fit_with_auto_false_and_no_strategy_builds_empty_plan(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(auto=False),
    )

    fitted = strategy.fit(train_td)

    assert isinstance(fitted, OptionalService)
    assert fitted.plan is not None
    assert fitted.fitted_handlers == []
    assert fitted._cached_handler_paths == []
    assert fitted._input_hash is None
    assert fitted._plan_hash is None
    assert len(fitted.plan.steps) == 0

    predicted = strategy.predict(fitted, train_td)
    assert predicted is train_td


@pytest.mark.unit
def test_fit_passes_use_cache_to_service(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            use_cache=False,
            strategy={PreprocessingStepEnum.imputation: None},
        ),
    )

    fitted = strategy.fit(train_td)

    assert fitted.use_cache is False


@pytest.mark.unit
def test_predict_applies_fitted_handlers_without_refit(train_td, test_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            use_cache=False,
            strategy={PreprocessingStepEnum.imputation: None},
        ),
    )
    fitted = strategy.fit(train_td)
    handlers_before = list(fitted.fitted_handlers)

    predicted = strategy.predict(fitted, test_td)

    assert isinstance(predicted, TensorData)
    assert predicted.features.shape == test_td.features.shape
    assert not torch.isnan(predicted.features[:, 1]).any()
    assert predicted.features[0, 1] == 5.0
    assert fitted.fitted_handlers == handlers_before


@pytest.mark.unit
def test_predict_for_fit_matches_predict_invariant(train_td):
    """Guard: predict_for_fit must stay equivalent to predict for impute/scale.

    Only row-deleting imputation differs (see the dedicated test below).
    """
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            use_cache=False,
            strategy={PreprocessingStepEnum.imputation: None},
        ),
    )
    fitted = strategy.fit(train_td)

    via_predict = strategy.predict(fitted, train_td)
    via_predict_for_fit = strategy.predict_for_fit(fitted, train_td)

    assert torch.allclose(via_predict.features, via_predict_for_fit.features, equal_nan=True)
    assert not torch.isnan(via_predict_for_fit.features[:, 1]).any()
    assert via_predict_for_fit.features[1, 1] == 5.0


@pytest.mark.unit
def test_row_deletion_applies_to_training_sample_only(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            use_cache=False,
            strategy={PreprocessingStepEnum.imputation: ImputationMethodEnum.delete_raw},
        ),
    )
    fitted = strategy.fit(train_td)
    handlers = deepcopy(fitted.fitted_handlers)
    missing_rows = int(torch.isnan(train_td.features).any(dim=1).sum())
    assert missing_rows > 0

    for_fit = strategy.predict_for_fit(fitted, train_td)
    predicted = strategy.predict(fitted, train_td)

    assert for_fit.features.shape[0] == train_td.features.shape[0] - missing_rows
    assert not torch.isnan(for_fit.features).any()
    assert predicted.features.shape == train_td.features.shape
    assert list(predicted.idx) == list(train_td.idx)
    assert vars(fitted.fitted_handlers[0]) == vars(handlers[0])


@pytest.mark.unit
def test_fit_raises_for_unsupported_data_type():
    unsupported = TensorData(
        state=StateEnum.FIT,
        features=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.image,
        idx=np.array([0, 1]),
        target=np.array([0, 1]),
    )
    strategy = OptionalPreprocessingStrategy('optional_preprocessing')

    with pytest.raises(FedotValidationError, match='Optional preprocessing is not supported'):
        strategy.fit(unsupported)


@pytest.mark.unit
def test_fit_uses_flat_imputation_and_scaling_params(train_td):
    strategy = OptionalPreprocessingStrategy(
        'optional_preprocessing',
        OperationParameters(
            auto=False,
            imputation_method='mean',
            scaling_method='none',
        ),
    )

    fitted = strategy.fit(train_td)

    assert len(fitted.plan.steps) == 1
    assert fitted.plan.steps[0].step == PreprocessingStepEnum.imputation
    assert fitted.plan.steps[0].method == ImputationMethodEnum.mean


@pytest.mark.unit
@pytest.mark.parametrize(
    'params, expected',
    [
        # auto=True (default): OptionalStepSpec.flat_auto_default → imputation/scaling auto, filtering skip
        (
            {'auto': True},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
            },
        ),
        (
            {},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
            },
        ),
        # auto=True + explicit method overrides defaults
        (
            {
                'auto': True,
                'imputation_method': 'median',
                'scaling_method': 'standard',
            },
            {
                PreprocessingStepEnum.imputation: ImputationMethodEnum.median,
                PreprocessingStepEnum.scaling: ScalingMethodEnum.standard,
            },
        ),
        # auto=True + none skips a default-enabled step
        (
            {'auto': True, 'scaling_method': 'none'},
            {
                PreprocessingStepEnum.imputation: None,
            },
        ),
        # auto=True + method enables a default-disabled step
        (
            {'auto': True, 'filtering_method': 'variance'},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
                PreprocessingStepEnum.filtering: FilteringMethodEnum.variance,
            },
        ),
        # auto=True + filtering_method='auto' enables filtering as planner auto
        (
            {'auto': True, 'filtering_method': 'auto'},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
                PreprocessingStepEnum.filtering: None,
            },
        ),
        # explicit 'auto' string is equivalent to planner auto (None stage config)
        (
            {
                'auto': False,
                'imputation_method': 'auto',
                'scaling_method': 'auto',
            },
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
            },
        ),
        # auto=False: unset methods are skipped
        (
            {'auto': False},
            {},
        ),
        # auto=False: only explicitly set methods apply
        (
            {
                'auto': False,
                'imputation_method': 'mean',
                'scaling_method': 'none',
                'filtering_method': 'quantile',
            },
            {
                PreprocessingStepEnum.imputation: ImputationMethodEnum.mean,
                PreprocessingStepEnum.filtering: FilteringMethodEnum.quantile,
            },
        ),
    ],
)
def test_build_optional_strategy_flat_knob_variants(train_td, params, expected):
    from fedot.core.operations.strategies.data_operations.optional_config import (
        OptionalStrategySpec,
        build_optional_strategy_from_node_params,
    )

    strategy = build_optional_strategy_from_node_params(train_td, params)

    assert isinstance(strategy, OptionalStrategySpec)
    assert dict(strategy) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    'params, expected',
    [
        # TS flat_auto_default: imputation/scaling on, image_preprocessing off
        (
            {'auto': True},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
            },
        ),
        (
            {
                'auto': True,
                'imputation_method': 'ts_mean',
                'scaling_method': 'seasonal',
                'image_preprocessing_method': 'gamma_correction',
            },
            {
                PreprocessingStepEnum.imputation: ImputationMethodEnum.ts_mean,
                PreprocessingStepEnum.scaling: ScalingMethodEnum.seasonal,
                PreprocessingStepEnum.image_preprocessing: (
                    ImagePreprocessingMethodEnum.gamma_correction
                ),
            },
        ),
        # filtering is tabular-only; ignored for TS flat knobs
        (
            {'auto': True, 'filtering_method': 'variance'},
            {
                PreprocessingStepEnum.imputation: None,
                PreprocessingStepEnum.scaling: None,
            },
        ),
    ],
)
def test_build_optional_strategy_flat_knob_variants_for_ts(params, expected):
    from fedot.core.operations.strategies.data_operations.optional_config import (
        OptionalStrategySpec,
        build_optional_strategy_from_node_params,
    )

    ts_td = TensorDataCreator.create(
        np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0]], dtype=np.float32),
        backend_name='cpu',
        data_type='time_series',
    )
    strategy = build_optional_strategy_from_node_params(ts_td, params)

    assert isinstance(strategy, OptionalStrategySpec)
    assert dict(strategy) == expected


@pytest.mark.unit
def test_build_optional_strategy_rejects_unknown_flat_method(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params

    with pytest.raises(FedotValidationError, match='Unsupported imputation_method'):
        build_optional_strategy_from_node_params(
            train_td,
            {'imputation_method': 'not-a-method'},
        )


@pytest.mark.unit
def test_build_optional_strategy_rejects_flat_method_from_other_data_type(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params

    with pytest.raises(FedotValidationError, match='Unsupported imputation_method'):
        build_optional_strategy_from_node_params(
            train_td,
            {'imputation_method': 'ts_mean'},
        )

    ts_td = TensorDataCreator.create(
        np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0]], dtype=np.float32),
        backend_name='cpu',
        data_type='time_series',
    )
    with pytest.raises(FedotValidationError, match='Unsupported imputation_method'):
        build_optional_strategy_from_node_params(
            ts_td,
            {'imputation_method': 'mean'},
        )


@pytest.mark.unit
def test_build_optional_strategy_rejects_unknown_step(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params

    with pytest.raises(FedotValidationError, match='Unknown optional preprocessing step'):
        build_optional_strategy_from_node_params(
            train_td,
            {'strategy': {PreprocessingStepEnum.encoding: None}},
        )


@pytest.mark.unit
def test_build_optional_strategy_rejects_step_from_other_data_type(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params

    with pytest.raises(FedotValidationError, match='Unknown optional preprocessing step'):
        build_optional_strategy_from_node_params(
            train_td,
            {'strategy': {PreprocessingStepEnum.image_preprocessing: 'auto'}},
        )

    ts_td = TensorDataCreator.create(
        np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0]], dtype=np.float32),
        backend_name='cpu',
        data_type='time_series',
    )
    with pytest.raises(FedotValidationError, match='Unknown optional preprocessing step'):
        build_optional_strategy_from_node_params(
            ts_td,
            {'strategy': {PreprocessingStepEnum.filtering: 'auto'}},
        )


@pytest.mark.unit
def test_build_optional_strategy_rejects_unknown_method(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import build_optional_strategy_from_node_params

    with pytest.raises(FedotValidationError, match='Unsupported method'):
        build_optional_strategy_from_node_params(
            train_td,
            {'strategy': {PreprocessingStepEnum.imputation: 'not-a-method'}},
        )


@pytest.mark.unit
def test_build_optional_strategy_validates_explicit_override(train_td):
    from fedot.core.operations.strategies.data_operations.optional_config import (
        OptionalStrategySpec,
        build_optional_strategy_from_node_params,
    )

    strategy = build_optional_strategy_from_node_params(
        train_td,
        {
            'strategy': {
                PreprocessingStepEnum.imputation: [{
                    'method': ImputationMethodEnum.mean,
                    'features_idx': [1],
                    'step_args': None,
                }]
            }
        },
    )

    assert isinstance(strategy, OptionalStrategySpec)
    assert PreprocessingStepEnum.imputation in strategy
    assert strategy[PreprocessingStepEnum.imputation][0]['method'] == ImputationMethodEnum.mean
