import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.implementations.models.neural import TorchLinearClassifier
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


@pytest.mark.unit
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))])
@pytest.mark.parametrize('labels,fraction,expected_validation_size', [
    ([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 0.1, 1),
    ([0, 1, 2], 0.34, 0),
])
def test_classifier_fits_with_all_classes_in_training(
        device, labels, fraction, expected_validation_size, monkeypatch):
    data = TensorData(
        task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.tabular,
        features=torch.arange(len(labels) * 2, device=device, dtype=torch.float32).reshape(-1, 2),
        target=torch.tensor(labels, device=device)[:, None],
    )
    observed = []
    original_fit_module = TorchLinearClassifier._fit_module

    def fit_module(self, features, target, train_idx, validation_idx):
        observed.append((target[train_idx].clone(), len(validation_idx)))
        return original_fit_module(self, features, target, train_idx, validation_idx)

    monkeypatch.setattr(TorchLinearClassifier, '_fit_module', fit_module)
    model = TorchLinearClassifier(OperationParameters(
        device=device, epochs=2, validation_fraction=fraction, random_state=42)).fit(data)

    assert len(observed) == 1
    train_target, validation_size = observed[0]
    assert validation_size == expected_validation_size
    torch.testing.assert_close(torch.unique(train_target), torch.arange(len(model.classes_), device=device))
    probabilities = model.predict_proba(data).predict
    assert probabilities.device == data.features.device
    assert probabilities.shape == (len(labels), len(model.classes_))
    assert torch.isfinite(probabilities).all()


@pytest.mark.unit
def test_classifier_internal_validation_separates_original_objects(monkeypatch):
    origins = torch.arange(10).repeat_interleave(3)
    data = TensorData(
        task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.tabular,
        features=origins.float()[:, None], target=(origins % 2)[:, None],
        idx=torch.arange(len(origins)), row_origin_idx=origins,
    )
    observed = []
    original_fit_module = TorchLinearClassifier._fit_module

    def fit_module(self, features, target, train_idx, validation_idx):
        assert len(validation_idx) == 6
        assert not torch.isin(origins[train_idx], origins[validation_idx]).any()
        observed.append(True)
        return original_fit_module(self, features, target, train_idx, validation_idx)

    monkeypatch.setattr(TorchLinearClassifier, '_fit_module', fit_module)
    TorchLinearClassifier(OperationParameters(epochs=1, validation_fraction=0.2)).fit(data)
    assert observed == [True]
