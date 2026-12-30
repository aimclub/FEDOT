import numpy as np
import pytest
import torch

from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def _make_tensor_data():
    return TensorData(
        state=StateEnum.FIT,
        features=torch.arange(12, dtype=torch.float32).reshape(6, 2),
        target=torch.tensor([0, 1, 0, 1, 0, 1]),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        idx=np.arange(6),
    )


def test_data_source_splitter_build_uses_tensor_holdout_setup(monkeypatch):
    splitter = DataSourceSplitter(
        cv_folds=None, split_ratio=0.5, shuffle=False, stratify=False)
    tensor_data = _make_tensor_data()
    train_data = _make_tensor_data()
    test_data = _make_tensor_data()
    captured = {}

    def fake_train_test_tensor_data_setup(data, split_ratio, **kwargs):
        captured['tensor_data'] = data
        captured['split_ratio'] = split_ratio
        captured.update(kwargs)
        return train_data, test_data

    monkeypatch.setattr(
        'fedot.core.optimisers.objective.data_source_splitter.train_test_tensor_data_setup',
        fake_train_test_tensor_data_setup,
    )

    producer = splitter.build(tensor_data)
    produced_train, produced_test = next(producer())

    assert captured['tensor_data'] is tensor_data
    assert captured['split_ratio'] == 0.5
    assert captured['stratify'] is False and captured['shuffle'] is False and captured['random_seed'] == 42
    assert produced_train is train_data
    assert produced_test is test_data
    assert isinstance(producer.evaluation_data_version, str)
    assert producer.evaluation_data_version


def test_data_source_splitter_build_keeps_tensor_data_shape(monkeypatch):
    splitter = DataSourceSplitter(
        cv_folds=None, split_ratio=0.5, shuffle=False, stratify=False)
    tensor_data = _make_tensor_data()
    train_data = _make_tensor_data()
    test_data = _make_tensor_data()

    monkeypatch.setattr(
        'fedot.core.optimisers.objective.data_source_splitter.train_test_tensor_data_setup',
        lambda data, split_ratio, **kwargs: (train_data, test_data),
    )

    producer = splitter.build(tensor_data)
    produced_train, produced_test = next(producer())

    assert produced_train.features.shape[1] == tensor_data.features.shape[1]
    assert produced_test.features.shape[1] == tensor_data.features.shape[1]
    assert produced_train.target is not None
    assert produced_test.target is not None


def _ordered_data(task_type):
    return TensorData(features=torch.arange(150, dtype=torch.float32).reshape(-1, 1),
                      target=torch.arange(150) // 50, task=Task(task_type, None if task_type is not
                                                                TaskTypesEnum.ts_forecasting else _ts_params()),
                      data_type=DataTypesEnum.tabular, idx=torch.arange(150))


def _ts_params():
    from fedot.core.repository.tasks import TsForecastingParams
    return TsForecastingParams(forecast_length=5)


def test_holdout_stratifies_classes_sorted_by_label():
    data = _ordered_data(TaskTypesEnum.classification)
    train, test = next(DataSourceSplitter(shuffle=True, stratify=True, random_seed=1).build(data)())
    assert torch.unique(test.target, return_counts=True)[1].tolist() == [10, 10, 10]
    assert torch.equal(train.features[:, 0].long(), train.idx)


@pytest.mark.parametrize('seed', [1, 2])
def test_holdout_shuffle_is_seeded_and_disjoint(seed):
    data = _ordered_data(TaskTypesEnum.regression)
    train, test = next(DataSourceSplitter(shuffle=True, random_seed=seed).build(data)())
    again, _ = next(DataSourceSplitter(shuffle=True, random_seed=seed).build(data)())
    other, _ = next(DataSourceSplitter(shuffle=True, random_seed=seed + 10).build(data)())
    assert torch.equal(torch.cat([train.idx, test.idx]).sort().values, torch.arange(150))
    assert torch.equal(train.idx, again.idx) and not torch.equal(train.idx, other.idx)
    assert not torch.equal(test.idx, torch.arange(120, 150))


def test_holdout_without_shuffle_and_time_series_stay_sequential():
    regression = _ordered_data(TaskTypesEnum.regression)
    _, test = next(DataSourceSplitter(shuffle=False).build(regression)())
    assert torch.equal(test.idx, torch.arange(120, 150))
    series = _ordered_data(TaskTypesEnum.ts_forecasting)
    _, test = next(DataSourceSplitter(shuffle=True, split_ratio=0.8).build(series)())
    assert torch.equal(test.idx, torch.arange(120, 150))
