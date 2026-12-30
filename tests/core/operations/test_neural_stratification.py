"""New neural families use the shared split and training lifecycle."""
import pytest
import torch
from torch import nn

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
def test_validation_keeps_rare_classes_and_resampled_rows_together(monkeypatch):
    origins = torch.arange(8).repeat_interleave(3)
    data = data_for(torch.where(origins == 7, 40, 2).tolist(), origins=origins)
    model = neural.ResNetClassifier(OperationParameters(val_fraction=0.25, num_emb_n_bins=0))

    def capture_fit(train, validation):
        assert len(validation['y']) == 6
        assert (train['y'] == 1).sum() == 3
        assert not torch.isin(train['x_num'][:, 0], validation['x_num'][:, 0]).any()

    monkeypatch.setattr(model, '_make_model', lambda width: nn.Linear(width, 2))
    monkeypatch.setattr(model, '_fit_model', capture_fit)
    model.fit(data)
    torch.testing.assert_close(model.classes_, torch.unique(data.target))


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS + REGRESSORS)
@pytest.mark.parametrize('device', DEVICES)
def test_models_train_without_validation_and_keep_the_final_weights(model_class, device, monkeypatch):
    pytest.importorskip('tabm' if issubclass(model_class, neural.TabMImplementation) else 'rtdl_revisiting_models')
    classification = model_class in CLASSIFIERS
    target = [0, 0, 1, 1, 2, 2] if classification else list(range(12))
    data = data_for(target, device)
    if not classification:
        data.task = Task(TaskTypesEnum.regression)
    initial = []
    make_model = model_class._make_model

    def make(self, width):
        model = make_model(self, width)
        initial.append({key: value.detach().clone() for key, value in model.named_parameters()})
        return model

    monkeypatch.setattr(model_class, '_make_model', make)
    monkeypatch.setattr(model_class, '_validation_loss', lambda *args: pytest.fail('No validation was requested'))
    model = model_class(OperationParameters(
        n_epochs=2, patience=0, val_fraction=0.8 if classification else 0,
        d_block=16, n_blocks=1, tabm_k=2, attention_n_heads=4, num_emb_n_bins=0,
        batch_size=8, random_state=42,
    )).fit(data)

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
