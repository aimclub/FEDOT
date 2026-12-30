from datetime import timedelta
from unittest.mock import Mock

import func_timeout
import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.pipelines.node import PipelineNode, PrimaryNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def test_timed_worker_cannot_publish_late_state_after_timeout(monkeypatch):
    graph = Pipeline(PrimaryNode('torch_linear'))
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table, torch.ones((2, 2)))
    pending = []
    cleaned = []
    original_unfit = Pipeline.unfit

    def late_fit(self, tensor_data, **kwargs):
        self.fitted_operation = object()
        return tensor_data

    def timeout(seconds, function, args):
        pending.append(lambda: function(*args))
        raise func_timeout.FunctionTimedOut()

    def unfit(self, *args, **kwargs):
        cleaned.append(self)
        original_unfit(self, *args, **kwargs)

    monkeypatch.setattr(PipelineNode, 'fit', late_fit)
    monkeypatch.setattr(Pipeline, 'unfit', unfit)
    monkeypatch.setattr(func_timeout, 'func_timeout', timeout)
    with pytest.raises(TimeoutError):
        graph.fit(data, time_constraint=timedelta(milliseconds=100))
    assert not graph.is_fitted
    pending[0]()
    assert not graph.is_fitted
    assert len(cleaned) == 1 and cleaned[0] is not graph
    assert not cleaned[0].is_fitted


def test_timed_worker_releases_owned_state_on_success(monkeypatch):
    graph = Pipeline(PrimaryNode('torch_linear'))
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table, torch.ones((2, 2)))
    worker = []

    def fit(self, tensor_data, **kwargs):
        worker.append(self)
        self.fitted_operation = 'fitted-model'
        return tensor_data

    monkeypatch.setattr(PipelineNode, 'fit', fit)
    assert graph.fit(data, time_constraint=timedelta(seconds=1)) == data
    assert graph.is_fitted and worker[0].fitted_operation is None
    graph.unfit()


def test_timed_worker_does_not_publish_state_when_cache_commit_fails(monkeypatch):
    graph = Pipeline(PrimaryNode('torch_linear'))
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table, torch.ones((2, 2)))
    backend = Mock()
    backend.save_node_prediction.side_effect = RuntimeError('cache commit failed')

    def fit(self, tensor_data, predictions_cache, fold_id):
        self.fitted_operation = 'fitted-model'
        predictions_cache.save_node_prediction('node', 'raw', fold_id, tensor_data)
        return tensor_data

    monkeypatch.setattr(PipelineNode, 'fit', fit)

    with pytest.raises(RuntimeError, match='cache commit failed'):
        graph.fit(
            data,
            time_constraint=timedelta(seconds=1),
            predictions_cache=backend,
            fold_id=0,
        )

    assert not graph.is_fitted
    assert graph.computation_time is None
    backend.save_node_prediction.assert_called_once()


def test_timed_worker_cannot_publish_late_prediction_after_timeout(monkeypatch):
    graph = Pipeline(PrimaryNode('torch_linear'))
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table, torch.ones((2, 2)))
    backend = Mock()
    pending = []

    def late_fit(self, tensor_data, predictions_cache, fold_id):
        predictions_cache.save_node_prediction('node', 'raw', fold_id, tensor_data)
        return tensor_data

    def timeout(seconds, function, args):
        pending.append(lambda: function(*args))
        raise func_timeout.FunctionTimedOut()

    monkeypatch.setattr(PipelineNode, 'fit', late_fit)
    monkeypatch.setattr(func_timeout, 'func_timeout', timeout)

    with pytest.raises(TimeoutError):
        graph.fit(data, time_constraint=timedelta(milliseconds=100), predictions_cache=backend, fold_id=0)

    with pytest.raises(RuntimeError, match='closed'):
        pending[0]()
    backend.save_node_prediction.assert_not_called()


def _recorded_native_limits(monkeypatch):
    from fedot.core.operations.implementations.models.boosting import FedotLightGBMImplementation

    seen = []
    original = FedotLightGBMImplementation._fit_callbacks

    def record(self):
        seen.append(self.params.get('fit_time_limit'))
        return original(self)

    monkeypatch.setattr(FedotLightGBMImplementation, '_fit_callbacks', record)
    return seen


def _classification_data():
    generator = torch.Generator().manual_seed(0)
    return TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.table,
                      torch.randn((40, 3), generator=generator), target=torch.arange(40) % 2)


def test_timed_fit_gives_boosting_a_native_limit_only_for_this_call(monkeypatch):
    seen = _recorded_native_limits(monkeypatch)
    graph = Pipeline(PipelineNode(content={'name': 'lgbm', 'params': {'n_estimators': 5, 'use_eval_set': False}}))

    graph.fit(_classification_data(), time_constraint=timedelta(seconds=10))
    graph.unfit()
    graph.fit(_classification_data())

    assert seen == [pytest.approx(9.0), None]
    assert 'fit_time_limit' not in graph.root_node.parameters


def test_explicit_native_limit_is_kept():
    graph = Pipeline(PipelineNode(content={'name': 'lgbm', 'params': {'n_estimators': 5, 'fit_time_limit': 7.0}}))

    graph.fit(_classification_data(), time_constraint=timedelta(seconds=10))

    assert graph.root_node.parameters['fit_time_limit'] == 7.0
