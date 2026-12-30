from datetime import timedelta

import pytest

from fedot.core.pipelines.pipeline_rules import (
    OutputModeEnum,
    build_pipeline_postprocess_plan,
    is_native_time_limited,
    native_fit_time_limit,
    normalize_output_mode,
    resolve_pipeline_predict_modes,
)
from fedot.core.pipelines.schemas import validate_pipeline_output_mode
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.validation.errors import FedotValidationError


def test_normalize_output_mode_accepts_enum_and_string():
    assert normalize_output_mode(OutputModeEnum.AUTO) is OutputModeEnum.AUTO
    assert normalize_output_mode('decoded') is OutputModeEnum.DECODED


def test_validate_pipeline_output_mode_rejects_unknown_value():
    with pytest.raises(FedotValidationError, match='Invalid output mode'):
        validate_pipeline_output_mode('unknown_mode')


def test_resolve_pipeline_predict_modes_auto_classification_uses_labels():
    modes = resolve_pipeline_predict_modes(
        OutputModeEnum.AUTO, TaskTypesEnum.classification)

    assert modes.operation_output_mode == 'labels'
    assert modes.pipeline_output_mode is OutputModeEnum.AUTO


def test_resolve_pipeline_predict_modes_keeps_legacy_operation_modes():
    modes = resolve_pipeline_predict_modes('probs', TaskTypesEnum.classification)

    assert modes.operation_output_mode == 'probs'
    assert modes.pipeline_output_mode is OutputModeEnum.RAW


def test_build_pipeline_postprocess_plan_for_auto_modes():
    classification_plan = build_pipeline_postprocess_plan(
        'auto', TaskTypesEnum.classification)
    ts_plan = build_pipeline_postprocess_plan(
        OutputModeEnum.AUTO, TaskTypesEnum.ts_forecasting)

    assert classification_plan.should_restore_inverse_target_encoding is True
    assert classification_plan.should_flatten_prediction is False
    assert ts_plan.should_flatten_prediction is True
    assert ts_plan.should_restore_inverse_target_encoding is False


def test_build_pipeline_postprocess_plan_for_explicit_modes():
    raw_plan = build_pipeline_postprocess_plan('raw', TaskTypesEnum.classification)
    decoded_plan = build_pipeline_postprocess_plan(
        'decoded', TaskTypesEnum.classification)
    flat_plan = build_pipeline_postprocess_plan(
        'flattened', TaskTypesEnum.ts_forecasting)

    assert raw_plan == build_pipeline_postprocess_plan(
        OutputModeEnum.RAW, TaskTypesEnum.regression)
    assert decoded_plan.should_restore_inverse_target_encoding is True
    assert decoded_plan.should_flatten_prediction is False
    assert flat_plan.should_flatten_prediction is True
    assert flat_plan.should_restore_inverse_target_encoding is False


def test_build_pipeline_postprocess_plan_rejects_flattened_for_classification():
    with pytest.raises(FedotValidationError, match='FLATTENED is numeric-only'):
        build_pipeline_postprocess_plan(
            OutputModeEnum.FLATTENED, TaskTypesEnum.classification)


def test_validate_pipeline_output_mode_rejects_flattened_for_classification():
    with pytest.raises(FedotValidationError, match='FLATTENED is numeric-only'):
        validate_pipeline_output_mode(
            OutputModeEnum.FLATTENED,
            task_type=TaskTypesEnum.classification,
        )


def test_native_fit_time_limit_splits_the_budget_between_boosting_fits():
    assert native_fit_time_limit(timedelta(seconds=100), boosting_nodes=2) == pytest.approx(45.)
    # cross-fitting runs the pipeline once per fold within the same budget
    assert native_fit_time_limit(timedelta(seconds=100), boosting_nodes=2, fits=3) == pytest.approx(15.)
    assert native_fit_time_limit(timedelta(seconds=100), boosting_nodes=0) is None
    assert native_fit_time_limit(timedelta(milliseconds=1), boosting_nodes=1) == 0.1


def test_native_time_limited_operations_include_boosting_variants_only():
    assert is_native_time_limited('lgbm') and is_native_time_limited('catboostreg')
    assert is_native_time_limited('xgboost/custom')
    assert not is_native_time_limited('rf')
