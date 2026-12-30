from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.strategies.temporal_extensions import (
    apply_temporal_transform, is_temporal_window_transform, temporal_transform_request,
)
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams
from fedot.extensions.contracts import ArrayBackend, ExtensionContractError
from fedot.extensions.runtime_contracts import TemporalTransformOutput, TransformInput
from fedot.extensions.runtime_rules import transform_features


def _data():
    return TensorData(task=Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(3)),
                      data_type=DataTypesEnum.ts, features=torch.arange(20.)[None, :],
                      target=torch.full((1, 3), 999.), idx=np.array([0]),
                      fingerprint='stale', trace_uuid='stale')


def _spec(backend=ArrayBackend.numpy):
    return SimpleNamespace(capabilities=SimpleNamespace(backend=backend, tags=('ts_to_table',)))


def _output():
    return TemporalTransformOutput(np.ones((2, 4)), np.array([[4., 5., 6.], [5., 6., 7.]]), np.array([4, 5]))


@pytest.mark.parametrize('backend', [ArrayBackend.numpy, ArrayBackend.torch])
@pytest.mark.parametrize('fitting', [False, True])
def test_request_contains_private_history_and_actual_horizon_only(backend, fitting):
    data = _data()
    request = temporal_transform_request(data, backend, fit_stage=fitting)
    assert request.horizon == 3 and request.fit_stage is fitting
    assert request.features.shape == (20,)
    assert not hasattr(request, 'target')
    request.features[0] = -1
    assert data.features[0, 0].item() == 0


def test_window_output_replaces_targets_indices_and_stale_metadata():
    data = _data()
    output = _output()
    instance = SimpleNamespace(transform_temporal=lambda request: output)
    result = apply_temporal_transform(_spec(), instance, data, fit_stage=True)
    assert result.features.shape == (2, 4) and result.target.shape == (2, 3)
    assert result.idx.tolist() == [4, 5]
    assert result.data_type is DataTypesEnum.tabular
    assert result.fingerprint is None and result.trace_uuid is None and result.preparation_state is None
    result.features[0, 0] = -1
    result.target[0, 0] = -1
    result.idx[0] = -1
    assert output.features[0, 0] == 1 and output.target[0, 0] == 4 and output.idx[0] == 4
    assert data.features.shape == (1, 20) and data.target[0, 0] == 999


@pytest.mark.parametrize('changes', [
    {'features': np.zeros(2)}, {'features': np.zeros((0, 4))}, {'features': np.full((2, 4), np.nan)},
    {'features': np.ones((2, 4), dtype=complex)}, {'features': np.ones((2, 4), dtype=bool)},
    {'features': [1, 2]}, {'target': None}, {'target': np.ones((2, 20))},
    {'target': np.full((2, 3), np.inf)}, {'idx': np.array([1])}, {'idx': np.array([1, 1])},
    {'idx': np.array([5, 6])}, {'idx': np.array([5, 4])}, {'idx': np.array([4, 19])},
    {'idx': np.array([4., 5.])}, {'idx': np.array([-1, 2])},
    {'idx': np.ones((2, 1))}, {'idx': [1, 2]},
])
def test_malformed_temporal_outputs_are_rejected(changes):
    instance = SimpleNamespace(transform_temporal=lambda request: replace(_output(), **changes))
    with pytest.raises(ExtensionContractError, match='.') as error:
        apply_temporal_transform(_spec(), instance, _data(), fit_stage=True)
    assert error.value.code == 'invalid_temporal_transform_output'


@pytest.mark.parametrize('output', [None, _output(), replace(_output(), target=None)])
def test_inference_requires_one_window_without_target(output):
    instance = SimpleNamespace(transform_temporal=lambda request: output)
    with pytest.raises(ExtensionContractError):
        apply_temporal_transform(_spec(), instance, _data(), fit_stage=False)


def test_missing_temporal_method_is_not_silently_replaced_by_ordinary_transform():
    with pytest.raises(ExtensionContractError) as error:
        apply_temporal_transform(_spec(), SimpleNamespace(transform=lambda x: x), _data(), fit_stage=True)
    assert error.value.code == 'missing_runtime_method'


@pytest.mark.parametrize('shape', [(2, 20), (1, 2, 20)])
def test_multiseries_or_multichannel_input_is_rejected_before_flattening(shape):
    data = replace(_data(), features=torch.zeros(shape), target=None, idx=np.arange(shape[0]))
    with pytest.raises(ValueError, match='one univariate'):
        temporal_transform_request(data, ArrayBackend.numpy, fit_stage=True)


@pytest.mark.parametrize('task, dtype, tags', [
    (TaskTypesEnum.regression, DataTypesEnum.ts, ('ts_to_table',)),
    (TaskTypesEnum.classification, DataTypesEnum.ts, ('ts_to_table',)),
    (TaskTypesEnum.ts_forecasting, DataTypesEnum.tabular, ('ts_to_table',)),
    (TaskTypesEnum.ts_forecasting, DataTypesEnum.ts, ()),
])
def test_temporal_path_requires_tag_task_and_raw_series_type(task, dtype, tags):
    spec = SimpleNamespace(capabilities=SimpleNamespace(tags=tags))
    data = SimpleNamespace(task=Task(task), data_type=dtype)
    assert not is_temporal_window_transform(spec, data)


def test_ordinary_transform_still_cannot_change_sample_count():
    instance = SimpleNamespace(transform=lambda values: np.ones((2, 3)))
    with pytest.raises(ExtensionContractError) as error:
        transform_features(_spec(), instance, TransformInput(np.ones((1, 20))), {})
    assert error.value.code == 'output_row_mismatch'


@pytest.mark.parametrize('start', [19, 20, 21])
def test_prediction_start_must_follow_history(start):
    output = TemporalTransformOutput(np.ones((1, 4)), None, np.array([start]))
    instance = SimpleNamespace(transform_temporal=lambda request: output)
    if start == 20:
        result = apply_temporal_transform(_spec(), instance, _data(), fit_stage=False)
        assert result.idx.tolist() == [20] and result.target is None
    else:
        with pytest.raises(ExtensionContractError):
            apply_temporal_transform(_spec(), instance, _data(), fit_stage=False)


def test_temporal_extension_needs_no_tabular_method_or_future_targets():
    from fedot.core.operations.strategies.extensions import ExtensionTransformStrategy
    from fedot.extensions import ExtensionManifest, ExternalTransformSpec, TransformCapabilities, extension_scope

    class Window:
        def fit(self, history, target):
            assert target is None
            np.testing.assert_array_equal(history, np.arange(20))
            return self

        def transform_temporal(self, request):
            if request.fit_stage:
                return _output()
            return TemporalTransformOutput(request.features[-4:][None, :], None, request.idx[:1])

    caps = TransformCapabilities((TaskTypesEnum.ts_forecasting,), (DataTypesEnum.ts,),
                                 DataTypesEnum.tabular, tags=('ts_to_table',))
    spec = ExternalTransformSpec('test_window', lambda: Window(), caps)
    with extension_scope(ExtensionManifest('window_test', '1', transforms=(spec,))):
        strategy = ExtensionTransformStrategy('test_window')
        fitted = strategy.fit(_data())
        assert strategy.predict_for_fit(fitted, _data()).target.shape == (2, 3)
        latest = strategy.predict(fitted, _data())
        torch.testing.assert_close(latest.features, _data().features[:, -4:])
        assert latest.target is None and latest.idx.tolist() == [20]
