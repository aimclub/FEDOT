from dataclasses import replace

import numpy as np
import pytest
import torch

from fedot import create_data
from fedot.core.data.split.temporal import plan_temporal_holdout
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter
from fedot.core.data.split.temporal import forecast_horizon
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams


@pytest.mark.parametrize('shape', [(1, 40), (3, 40), (2, 2, 40)])
def test_holdout_preserves_sample_axis_and_never_exposes_future(shape):
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    data = create_data(values, task='ts_forecasting', data_type='ts',
                       ts_forecast_horizon=4, without_target=True)
    snapshot = data.features.clone()
    train, test = next(DataSourceSplitter().build(data)())
    assert train.features.shape == (*shape[:-1], 36)
    torch.testing.assert_close(train.features, snapshot[..., :-4])
    torch.testing.assert_close(train.target, train.features)
    torch.testing.assert_close(test.features, train.features)
    torch.testing.assert_close(test.target, snapshot[..., -4:])
    torch.testing.assert_close(data.features, snapshot)
    train.features.add_(1000)
    torch.testing.assert_close(test.features, snapshot[..., :-4])


@pytest.mark.parametrize('horizon,blocks', [(True, None), (0, None), (40, None), (4, 2), (4, False)])
def test_invalid_temporal_plans_are_explicit(horizon, blocks):
    with pytest.raises(ValueError):
        plan_temporal_holdout((1, 40), horizon, blocks)


@pytest.mark.parametrize('shape', [(1, 96), (2, 3, 96)])
def test_horizon_splits_last_axis_only_and_discards_outer_target(shape):
    source = create_data(np.arange(np.prod(shape), dtype=float).reshape(shape),
                         task='ts_forecasting', data_type='ts', ts_forecast_horizon=12,
                         without_target=True)
    data = replace(source, target=torch.full_like(source.features, -1), fingerprint='source')
    train, valid = next(DataSourceSplitter().build(data)())
    assert train.features.shape == (*shape[:-1], 84)
    assert valid.target.shape == (*shape[:-1], 12)
    assert train.fingerprint is valid.fingerprint is None
    torch.testing.assert_close(valid.target, data.features[..., -12:])
    torch.testing.assert_close(valid.features, data.features[..., :84])
    torch.testing.assert_close(torch.as_tensor(valid.idx), torch.as_tensor(data.idx))


@pytest.mark.parametrize('horizon', [-1, 0, False, 1.0, 2])
def test_bad_or_conflicting_horizons_rejected_before_iteration(horizon):
    data = create_data(np.arange(20.), task=Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(1)),
                       data_type='ts', ts_forecast_horizon=1, without_target=True)
    with pytest.raises(ValueError, match='horizon'):
        DataSourceSplitter().build(replace(data, ts_forecast_horizon=horizon))


def test_unsupported_rolling_requests_cannot_be_downgraded():
    data = create_data(np.arange(20.), task='ts_forecasting', data_type='ts',
                       ts_forecast_horizon=4, without_target=True)
    assert forecast_horizon(data) == 4
    for splitter in (DataSourceSplitter(validation_blocks=2), DataSourceSplitter(cv_folds=3)):
        with pytest.raises(ValueError, match='rolling'):
            splitter.build(data)
