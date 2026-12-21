import numpy as np
import pytest
import torch
from torch import nn

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.models import neural
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


MODELS = [
    (neural.TabMClassifier, True, True),
    (neural.TabMRegressor, True, False),
    (neural.FTTransformerClassifier, False, True),
    (neural.FTTransformerRegressor, False, False),
    (neural.ResNetClassifier, False, True),
    (neural.ResNetRegressor, False, False),
]
CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
DEVICE_PAIRS = [
    ('cpu', 'cpu'),
    pytest.param('cuda:0', 'cuda:0', marks=CUDA_REQUIRED),
    pytest.param('cuda:0', 'cpu', marks=CUDA_REQUIRED),
    pytest.param('cpu', 'cuda:0', marks=CUDA_REQUIRED),
]


class NumericPreprocessor:
    def transform(self, numerical, categorical):
        return numerical, np.empty((len(numerical), 0), dtype=np.int64)


def raw_logits(features, tabm, classification):
    x, y = features[:, 0], features[:, 1]
    if classification:
        logits = torch.stack((x, -x, y), dim=1)
    else:
        logits = (x + 2 * y).unsqueeze(1)
    if tabm:
        # Different members: mean(softmax(logits)) != softmax(mean(logits)).
        logits = torch.stack((logits, -2 * logits + 0.3), dim=1)
    return logits


class RecordingNetwork(nn.Module):
    def __init__(self, tabm, classification):
        super().__init__()
        self.tabm = tabm
        self.classification = classification
        self.batch_sizes = []

    def forward(self, features, categorical=None):
        self.batch_sizes.append(len(features))
        return raw_logits(features, self.tabm, self.classification)


@pytest.mark.unit
@pytest.mark.parametrize('model_class,tabm,classification', MODELS)
@pytest.mark.parametrize('model_device,input_device', DEVICE_PAIRS)
@pytest.mark.parametrize('batch_size', [2, 16])
def test_prediction_stays_on_model_device_and_preserves_output_contract(
        monkeypatch, model_class, tabm, classification, model_device, input_device, batch_size):
    features = torch.tensor([[2., 1.], [-1., 3.], [0., -2.], [4., 1.], [-3., -1.]])
    task_type = TaskTypesEnum.classification if classification else TaskTypesEnum.regression
    data = TensorData(features=features.to(input_device), target=None,
                      idx=torch.arange(len(features), device=input_device),
                      task=Task(task_type), data_type=DataTypesEnum.tabular, numerical_idx=[0, 1])
    model = model_class(OperationParameters(eval_batch_size=batch_size))
    model.device_ = torch.device(model_device)
    model.preprocessor = NumericPreprocessor()
    model.model = RecordingNetwork(tabm, classification).to(model.device_)
    model.y_mean_, model.y_std_ = 3.5, 2.25
    if classification:
        model.classes_ = np.array([2.5, 10.5, 40.5], dtype=np.float64)

    # Reference: the previous CPU postprocessing, including TabM member averaging.
    logits = raw_logits(features, tabm, classification)
    if classification:
        expected = torch.softmax(logits, dim=-1).numpy()
        if tabm:
            expected = expected.mean(axis=1)
        expected_labels = model.classes_[expected.argmax(axis=1)]
    else:
        expected = logits.numpy().squeeze(-1)
        if tabm:
            expected = expected.mean(axis=1)
        expected = expected * model.y_std_ + model.y_mean_

    original_as_numpy = neural.as_numpy

    def features_only(value, *args, **kwargs):
        assert value is data.features, 'Unexpected NumPy conversion after model execution'
        return original_as_numpy(value, *args, **kwargs)

    monkeypatch.setattr(neural, 'as_numpy', features_only)
    raw = model._predict_raw(data)
    assert isinstance(raw, torch.Tensor)
    assert raw.device == model.device_
    assert not raw.requires_grad
    assert len(model.model.batch_sizes) == (len(features) + batch_size - 1) // batch_size
    assert max(model.model.batch_sizes) <= batch_size
    torch.testing.assert_close(raw.cpu(), torch.from_numpy(expected), rtol=1e-5, atol=1e-6)

    output = model.predict(data)
    assert isinstance(output, TensorData)
    assert output.predict.device == data.features.device
    assert output.features is data.features
    assert output.target is None
    assert output.task == data.task
    torch.testing.assert_close(output.idx, data.idx)
    assert data.predict is None
    if classification:
        probabilities = model.predict_proba(data)
        assert probabilities.predict.device == data.features.device
        assert probabilities.predict.shape == (len(features), len(model.classes_))
        torch.testing.assert_close(probabilities.predict.cpu(), torch.from_numpy(expected), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(probabilities.predict.sum(dim=1), torch.ones(len(features), device=input_device))
        torch.testing.assert_close(output.predict.cpu(), torch.from_numpy(expected_labels))
    else:
        assert output.predict.shape == (len(features),)
        torch.testing.assert_close(output.predict.cpu(), torch.from_numpy(expected), rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize('dtype', [np.int64, np.float32, np.float64])
def test_decode_prediction_keeps_original_labels_and_numpy_path(dtype):
    model = neural.TabMClassifier()
    model.classes_ = np.array([2, 10, 40], dtype=dtype)
    indices = np.array([2, 0, 1])
    expected = model.classes_[indices]
    np.testing.assert_array_equal(model._decode_prediction(indices), expected)
    actual = model._decode_prediction(torch.from_numpy(indices))
    torch.testing.assert_close(actual, torch.from_numpy(expected))
