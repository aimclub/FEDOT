"""Supervised windows change the sample axis; ordinary transforms must preserve it."""
from dataclasses import replace

import numpy as np
import torch

from fedot.core.backend.array_conversions import as_numpy, as_torch
from fedot.core.data.split.temporal import forecast_horizon, is_forecast_series
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.extensions.call_rules import invoke_once
from fedot.extensions.contracts import ArrayBackend, ExtensionContractError, ExtensionError
from fedot.extensions.runtime_contracts import TemporalTransformInput, TemporalTransformOutput


def is_temporal_window_transform(spec, data):
    return is_forecast_series(data) and 'ts_to_table' in spec.capabilities.tags


def temporal_transform_request(data, backend, *, fit_stage):
    shape = tuple(data.features.shape)
    if shape[:-1] not in ((1,), (1, 1)):
        raise ValueError('A window transform requires exactly one univariate series')
    horizon = forecast_horizon(data)
    if fit_stage and shape[-1] <= horizon:
        raise ValueError('The training history must contain a window before the forecast horizon')
    history = data.features.detach().reshape(-1)
    features = as_numpy(history, copy=True) if backend is ArrayBackend.numpy else history.clone()
    idx = np.arange(len(history)) if fit_stage else np.arange(len(history), len(history) + horizon)
    return TemporalTransformInput(features, horizon, fit_stage, idx)


def _fail(message):
    raise ExtensionContractError(ExtensionError('invalid_temporal_transform_output', message))


def _checked_array(value, name):
    if not isinstance(value, (np.ndarray, torch.Tensor)):
        _fail(f'{name} must be a numpy array or torch tensor')
    if isinstance(value, torch.Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            _fail(f'{name} must contain real numbers')
    elif value.dtype.kind not in 'iuf':
        _fail(f'{name} must contain real numbers')
    try:
        finite = torch.isfinite(value).all().item() if isinstance(value, torch.Tensor) else np.isfinite(value).all()
    except (TypeError, ValueError, RuntimeError):
        _fail(f'{name} must be a finite numeric array')
    if not finite:
        _fail(f'{name} must be finite')
    return value


def _window_keys(value, count, history_size, request):
    if not isinstance(value, (np.ndarray, torch.Tensor)) or value.ndim != 1:
        _fail('Window indices must be a one-dimensional array')
    if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        _fail('Window indices must be integers')
    idx = as_numpy(value, copy=True)
    if idx.dtype.kind not in 'iu' or len(idx) != count:
        _fail('Each window must have one integer index')
    if not request.fit_stage:
        if count != 1 or idx[0] != history_size:
            _fail('Inference must start exactly after the available history')
    elif (idx[0] < 1 or idx[-1] > history_size - request.horizon or np.any(idx[1:] <= idx[:-1])):
        _fail('Training window indices must increase strictly and leave a complete horizon')
    return idx


def _window_targets(target, data, idx, request):
    if not request.fit_stage:
        if target is not None:
            _fail('Inference windows must not contain a target')
        return None
    target = _checked_array(target, 'target')
    if tuple(target.shape) != (len(idx), request.horizon):
        _fail('Training targets must align with windows and the task horizon')
    values = as_torch(target, device=data.device, copy=True).to(dtype=data.features.dtype)
    windows = data.features.flatten().unfold(0, request.horizon, 1)
    positions = torch.as_tensor(idx.astype(np.int64), device=data.device)
    if not torch.equal(values, windows.index_select(0, positions)):
        _fail('Training targets do not match the history at the declared indices')
    return values


def apply_temporal_transform(spec, instance, data, *, fit_stage):
    request = temporal_transform_request(data, spec.capabilities.backend, fit_stage=fit_stage)
    method = getattr(instance, 'transform_temporal', None)
    if not callable(method):
        raise ExtensionContractError(ExtensionError(
            'missing_runtime_method', 'A ts_to_table transform must implement transform_temporal'))
    output = invoke_once(method, (((request,), {}),))
    if not isinstance(output, TemporalTransformOutput):
        _fail('A temporal transform must return TemporalTransformOutput')
    features = _checked_array(output.features, 'features')
    if features.ndim != 2 or any(size <= 0 for size in features.shape):
        _fail('Window features must have non-empty (windows, features) axes')
    if not fit_stage and features.shape[0] != 1:
        _fail('Forecast inference must return exactly the latest window')
    idx = _window_keys(output.idx, len(features), data.features.shape[-1], request)
    target = _window_targets(output.target, data, idx, request)
    tensor = as_torch(features, device=data.device, copy=True).to(dtype=data.features.dtype)
    return replace(data, features=tensor, target=target, idx=idx, predict=None,
                   data_type=DataTypesEnum.tabular, features_names=None, row_origin_idx=None, target_idx=None,
                   categorical_idx=[], categorical_features=None, categorical_source_idx=[], idx_mapping={},
                   preparation_state=None, fingerprint=None, trace_uuid=None)
