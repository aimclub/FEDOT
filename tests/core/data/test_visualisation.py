import matplotlib
import pytest
import torch

from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.data.visualisation import visualisation
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum

matplotlib.use('Agg')


def _data(task_type, target, predict=None):
    return TensorData(task=Task(task_type), data_type=DataTypesEnum.tabular, state=StateEnum.PREDICT,
                      features=torch.zeros(len(predict if target is None else target), 1), target=target,
                      predict=predict)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(visualisation.plt, 'show', lambda: None)
    yield
    visualisation.plt.close('all')


@pytest.mark.parametrize('probabilities, expected_curves', [
    (torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]]), 1),
    (torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]]), 3),
])
def test_plot_roc_auc_draws_curve_per_encoded_class(probabilities, expected_curves):
    target = torch.tensor([[0.], [1.], [0.], [1.]]) if expected_curves == 1 else torch.tensor([[0.], [1.], [2.], [0.]])
    data = _data(TaskTypesEnum.classification, target)

    visualisation.plot_roc_auc(data, _data(TaskTypesEnum.classification, target, predict=probabilities))

    labels = visualisation.plt.gca().get_legend_handles_labels()[1]
    assert len(labels) == expected_curves
    assert all('AUC = 1.00' in label for label in labels)


def test_plot_biplot_accepts_tensor_prediction():
    prediction = _data(TaskTypesEnum.regression, torch.tensor([[1.0], [2.0]]), predict=torch.tensor([1.5, 2.5]))

    visualisation.plot_biplot(prediction)

    assert len(visualisation.plt.gca().collections) == 1


def test_plot_biplot_requires_target():
    with pytest.raises(ValueError, match='Target must be not None'):
        visualisation.plot_biplot(_data(TaskTypesEnum.regression, None, predict=torch.tensor([1.0])))
