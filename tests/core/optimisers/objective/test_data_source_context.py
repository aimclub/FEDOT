import numpy as np
import pytest
import torch

from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.optimisers.objective.data_source_context import (
    ComposerDataSourceMode,
    build_external_holdout_composer_tensor_data_source_context,
    build_internal_composer_tensor_data_source_context,
)
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def _classification_tensor_data(size=10):
    return TensorData(
        state=StateEnum.FIT,
        features=torch.arange(size * 2, dtype=torch.float32).reshape(size, 2),
        target=torch.tensor([0, 1] * (size // 2)),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        idx=np.arange(size),
    )


@pytest.mark.parametrize('cv_folds, expected_folds', [(None, 1), (2, 2)])
def test_internal_composer_data_source_context_uses_requested_split(cv_folds, expected_folds):
    data = _classification_tensor_data()

    context = build_internal_composer_tensor_data_source_context(data, cv_folds=cv_folds)
    folds = list(context.data_producer())

    assert context.mode is ComposerDataSourceMode.internal_split
    assert context.validation_blocks is None
    assert len(folds) == expected_folds


def test_external_holdout_composer_data_source_context_uses_common_validation_data():
    train_data = _classification_tensor_data(size=8)
    validation_data = _classification_tensor_data(size=4)

    context = build_external_holdout_composer_tensor_data_source_context(
        train_data, validation_data)
    folds = list(context.data_producer())

    assert context.mode is ComposerDataSourceMode.external_holdout
    assert context.validation_blocks is None
    assert folds == [(train_data, validation_data)]


def test_internal_composer_data_source_context_split_follows_seed():
    data = _classification_tensor_data(size=40)

    def folds(seed):
        context = build_internal_composer_tensor_data_source_context(data, cv_folds=2, random_seed=seed)
        return [test.idx.tolist() for _, test in context.data_producer()]

    assert folds(1) == folds(1)
    assert folds(1) != folds(2)
