"""New neural families use the shared split and training lifecycle."""
import pytest
import torch
from torch import nn

from fedot.core.data.split.validation_split import train_validation_indices
from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.implementations.models import neural
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


CLASSIFIERS = [neural.TabMClassifier, neural.FTTransformerClassifier, neural.ResNetClassifier]
REGRESSORS = [neural.TabMRegressor, neural.FTTransformerRegressor, neural.ResNetRegressor]
DEVICES = ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))]


def data_for(target, device='cpu', origins=None):
    count = len(target)
    features = torch.arange(count * 3, device=device, dtype=torch.float32).reshape(count, 3)
    if origins is not None:
        features = features[origins]
    return TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular, features,
                      target=torch.tensor(target, device=device), numerical_idx=[0, 1, 2],
                      idx=torch.arange(count, device=device), row_origin_idx=origins)


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS)
@pytest.mark.parametrize('target,fraction,validation_size', [
    ([2, 2, 10, 10, 40, 40], 0.2, 1),
    ([2, 2, 10, 10, 40, 40], 0.8, 0),
    ([2] * 9 + [40], 0.4, 4),
])
def test_shared_split_is_used_without_converting_target_to_numpy(
        model_class, target, fraction, validation_size, monkeypatch):
    data = data_for(target)
    observed = []
    original_as_numpy = neural.as_numpy

    def as_numpy(value, *args, **kwargs):
        if isinstance(value, torch.Tensor):
            assert value.is_floating_point(), 'Class targets must stay in Torch'
        return original_as_numpy(value, *args, **kwargs)

    def fit_model(self, train, validation):
        observed.append(True)
        assert len(train['y']) == len(target) - validation_size
        assert torch.equal(torch.unique(train['y']), torch.arange(len(self.classes_)))
        assert (validation is None) is (validation_size == 0)
        if validation is not None:
            assert len(validation['y']) == validation_size

    monkeypatch.setattr(neural, 'as_numpy', as_numpy)
    monkeypatch.setattr(model_class, '_make_model', lambda self, width: nn.Linear(max(1, width), self._output_dim()))
    monkeypatch.setattr(model_class, '_fit_model', fit_model)
    model = model_class(OperationParameters(val_fraction=fraction, random_state=42)).fit(data)
    assert observed == [True]
    torch.testing.assert_close(model.classes_, torch.unique(data.target))
    assert model.device_ == data.device


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS)
def test_internal_validation_passes_original_row_groups(model_class, monkeypatch):
    origins = torch.arange(8).repeat_interleave(3)
    data = data_for((origins % 2).tolist(), origins=origins)
    splits = []

    def split(target, fraction, **kwargs):
        assert kwargs['row_origin_idx'] is data.row_origin_idx
        train, validation = train_validation_indices(target, fraction, **kwargs)
        assert not torch.isin(origins[train], origins[validation]).any()
        splits.append((train, validation))
        return train, validation

    monkeypatch.setattr(neural, 'train_validation_indices', split)
    monkeypatch.setattr(model_class, '_make_model', lambda self, width: nn.Linear(width, 2))
    monkeypatch.setattr(model_class, '_fit_model', lambda *args: None)
    model_class(OperationParameters(val_fraction=0.25)).fit(data)
    assert len(splits) == 1
    assert len(splits[0][1]) == 6


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS + REGRESSORS)
@pytest.mark.parametrize('device', DEVICES)
def test_models_train_without_validation_and_keep_the_final_weights(model_class, device, monkeypatch):
    classification = model_class in CLASSIFIERS
    target = [0, 0, 1, 1, 2, 2] if classification else list(range(12))
    data = data_for(target, device)
    if not classification:
        data.task = Task(TaskTypesEnum.regression)
    initial = []
    epochs = []
    make_model = model_class._make_model
    batch_indices = model_class._batch_indices

    def make(self, width):
        model = make_model(self, width)
        initial.append({key: value.detach().clone() for key, value in model.named_parameters()})
        return model

    def batches(self, count, size):
        epochs.append(True)
        return batch_indices(self, count, size)

    monkeypatch.setattr(model_class, '_make_model', make)
    monkeypatch.setattr(model_class, '_batch_indices', batches)
    monkeypatch.setattr(model_class, '_validation_loss', lambda *args: pytest.fail('No validation was requested'))
    model = model_class(OperationParameters(
        n_epochs=2, patience=0, val_fraction=0.8 if classification else 0,
        d_block=16, n_blocks=1, tabm_k=2, attention_n_heads=4, num_emb_n_bins=0,
        batch_size=8, random_state=42,
    )).fit(data)

    assert len(epochs) == 2
    assert not model.model.training
    assert any(not torch.equal(value, initial[0][key].to(value.device))
               for key, value in model.model.named_parameters())
    output = model.predict_proba(data) if classification else model.predict(data)
    assert output.predict.device == data.device
    assert torch.isfinite(output.predict).all()
    if classification:
        assert output.predict.shape == (len(target), 3)
    else:
        assert output.predict.shape == (len(target),)
        assert model.y_mean_.device == data.device
        torch.testing.assert_close(model.y_mean_, data.target.float().mean())
        torch.testing.assert_close(model.y_std_, data.target.float().std(correction=0))


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS + REGRESSORS)
def test_fit_requires_two_samples(model_class):
    data = data_for([0])
    with pytest.raises(ValueError, match='At least two samples'):
        model_class().fit(data)
