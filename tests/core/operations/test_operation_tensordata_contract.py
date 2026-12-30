from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.data_operation import DataOperation
from fedot.core.operations.strategies.base import EvaluationStrategy
from fedot.core.operations.model import Model
from fedot.core.operations.operation_execution import FittedOperationExecution
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


@pytest.fixture
def tensor_data():
    return TensorData(
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        features=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        target=torch.tensor([[0.0], [1.0]]),
        predict=torch.tensor([0.5, 0.6]),
    )


@pytest.mark.unit
def test_replace_predict_in_tensor_data_keeps_features(tensor_data):
    result = EvaluationStrategy._replace_predict_in_tensor_data(
        torch.tensor([0.2, 0.8]),
        tensor_data,
    )

    assert torch.equal(result.features, tensor_data.features)
    assert torch.equal(result.predict, torch.tensor([0.2, 0.8]))


@pytest.mark.unit
def test_replace_features_in_tensor_data_clears_predict(tensor_data):
    result = EvaluationStrategy._replace_features_in_tensor_data(
        torch.tensor([[10.0, 20.0], [30.0, 40.0]]),
        tensor_data,
    )

    assert torch.equal(result.features, torch.tensor(
        [[10.0, 20.0], [30.0, 40.0]]))
    assert result.predict is None
    assert torch.equal(result.target, tensor_data.target)


@pytest.mark.unit
def test_tensor_data_to_moves_prediction_with_model_runtime_fields(tensor_data):
    moved = tensor_data.to('cpu')

    assert moved.features.device.type == 'cpu'
    assert moved.target.device.type == 'cpu'
    assert moved.predict.device.type == 'cpu'


@pytest.mark.unit
def test_is_tensor_transform_operation_for_model_and_transform():
    assert Model('linear')._is_tensor_transform_operation() is False
    assert Model('torch_linear')._is_tensor_transform_operation() is False
    assert DataOperation('pca')._is_tensor_transform_operation() is True


@pytest.mark.unit
@pytest.mark.parametrize('operation', [Model('logit'), DataOperation('scaling')])
def test_fit_forwards_node_identity_to_prediction_cache(tensor_data, operation):
    cache = Mock()
    cache.load_node_prediction.return_value = None

    _, output = operation.fit(None, tensor_data, predictions_cache=cache,
                              fold_id='fold-1', descriptive_id='node-1')

    # Models with implementation variants qualify the node identity with the selected execution.
    key = ('node-1' if operation._fitted_execution is None else
           f'node-1|execution={operation._fitted_execution.resolution.cache_key}|output_device=cpu')
    cache.load_node_prediction.assert_called_once_with(key, 'default', 'fold-1', is_fit=True)
    cache.save_node_prediction.assert_called_once_with(key, 'default', 'fold-1', output, is_fit=True)


@pytest.mark.unit
@pytest.mark.parametrize('is_transform', [False, True])
def test_operation_predict_preserves_strategy_tensor_output(
        tensor_data, monkeypatch, is_transform):
    if is_transform:
        operation = DataOperation('pca')
        expected = EvaluationStrategy._replace_features_in_tensor_data(
            torch.tensor([[10.0, 20.0], [30.0, 40.0]]), tensor_data)
    else:
        operation = Model('torch_linear')
        expected = EvaluationStrategy._replace_predict_in_tensor_data(
            torch.tensor([0.2, 0.8]), tensor_data)
    calls = []
    fitted = SimpleNamespace()
    if not is_transform:
        # A fitted model carries its execution; the matching strategy is reused for inference.
        state = FittedOperationExecution(operation.resolve_execution(tensor_data), OperationParameters())
        fitted._fedot_execution = state
        operation._fitted_execution = state

    def predict(trained_operation, predict_data):
        calls.append((trained_operation, predict_data))
        return expected

    operation._eval_strategy = SimpleNamespace(predict=predict, execution_context=nullcontext)
    monkeypatch.setattr(operation, '_init', lambda *args, **kwargs: None)

    result = operation.predict(fitted, tensor_data)

    assert result is expected
    assert len(calls) == 1
    assert calls[0][0] is fitted
    assert calls[0][1] is tensor_data
    assert torch.equal(tensor_data.features,
                       torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(tensor_data.predict, torch.tensor([0.5, 0.6]))
