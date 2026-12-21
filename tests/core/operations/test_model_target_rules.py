import pytest
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.model_target_rules import model_fit_target
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def make_data(target, task_type=TaskTypesEnum.classification):
    return TensorData(features=torch.zeros(len(target), 2), target=target, idx=torch.arange(len(target)),
                      task=Task(task_type), data_type=DataTypesEnum.tabular)


@pytest.mark.parametrize('task_type', [TaskTypesEnum.classification, TaskTypesEnum.regression])
@pytest.mark.parametrize('target', [torch.tensor([0, 1, 1, 0]), torch.tensor([[0], [1], [1], [0]])])
def test_single_target_is_a_vector(task_type, target):
    assert torch.equal(model_fit_target(make_data(target, task_type)), torch.tensor([0, 1, 1, 0]))


def test_multi_output_regression_target_is_kept():
    target = torch.tensor([[0., 1.], [1., 2.], [2., 5.]])
    assert model_fit_target(make_data(target, TaskTypesEnum.regression)) is target


def test_multi_output_classification_with_equal_class_counts_is_kept():
    target = torch.tensor([[0, 5], [1, 7], [1, 7], [0, 5]])
    assert model_fit_target(make_data(target)) is target


def test_multi_output_classification_with_different_class_counts_is_rejected():
    target = torch.tensor([[0, 0], [1, 1], [1, 2], [0, 0]])
    with pytest.raises(ValueError, match=r'same number of classes in every target, got \[2, 3\]'):
        model_fit_target(make_data(target))
