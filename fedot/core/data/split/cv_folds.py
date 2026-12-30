from dataclasses import dataclass
from typing import Iterator, Optional, Tuple, Union

import numpy as np
import torch

from fedot.core.data.multimodal.multi_modal import MultiModalData
from fedot.core.repository.tasks import TaskTypesEnum
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.model_selection._split import StratifiedKFold

from fedot.core.data.input_data.data import InputData
from fedot.core.data.split.data_split import _split_input_data_by_indexes
from fedot.core.data.tensor_data import TensorData
from fedot.core.data.common.compatibility_rules import to_tensor_canonical_data_type
from fedot.core.repository.dataset_types import DataTypesEnum


def supports_tensor_cv(data: TensorData) -> bool:
    """TensorData K-fold (CV and OOF) covers tabular classification and regression."""
    return (to_tensor_canonical_data_type(data.data_type) is DataTypesEnum.tabular
            and data.task.task_type in (TaskTypesEnum.classification, TaskTypesEnum.regression))


def tensor_cv_indices(data: TensorData, cv_folds: int, *, shuffle: bool = False,
                      stratify: bool = True, random_seed: int = 42) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Device-local tabular K-fold indices, shared by ordinary CV and OOF.

    Validation folds partition all rows exactly once. Stratification balances
    joint target classes across folds; singletons are rejected because a full
    OOF pass cannot retain their class in every training subset. A class with
    fewer rows than ``cv_folds`` reduces the number of folds to its size, so every
    validation fold contains every class. Explicitly non-stratified classification
    splits must also retain all classes in train.
    """
    if not supports_tensor_cv(data):
        raise ValueError('TensorData CV supports tabular classification and regression.')
    if data.target is None:
        raise ValueError('TensorData CV requires target.')
    count = len(data.features)
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or not 2 <= cv_folds <= count:
        raise ValueError('cv_folds must be an integer between 2 and the number of rows.')
    device = data.device
    rows = torch.arange(count, device=device)
    order = torch.randperm(count, device=device, generator=torch.Generator(
        device=device).manual_seed(random_seed)) if shuffle else rows
    assignment = torch.empty_like(rows)
    if stratify and data.task.task_type is TaskTypesEnum.classification:
        _, groups, counts = torch.unique(data.target, dim=0, return_inverse=True, return_counts=True)
        if bool((counts < 2).any()):
            raise ValueError('Stratified CV requires at least two rows per class; singletons cannot be cross-fitted.')
        cv_folds = min(cv_folds, int(counts.min()))
        grouped = order[torch.argsort(groups[order], stable=True)]
        assignment.scatter_(0, grouped, rows % cv_folds)
    else:
        for fold_id, validation in enumerate(torch.tensor_split(order, cv_folds)):
            assignment[validation] = fold_id
    folds = tuple((rows[assignment != fold], rows[assignment == fold]) for fold in range(cv_folds))
    if not stratify and data.task.task_type is TaskTypesEnum.classification:
        _, groups, counts = torch.unique(data.target, dim=0, return_inverse=True, return_counts=True)
        if any(bool((torch.bincount(groups[test], minlength=len(counts)) == counts).any()) for _, test in folds):
            raise ValueError('Non-stratified CV removes a class from training; enable stratify=True '
                             'or provide a split that retains every class in train.')
    return folds


@dataclass(frozen=True)
class TensorDataFoldSource:
    """Versioned folds storing one dataset and row indices, not K data copies.

    As with other versioned producers, the source is immutable for the evaluation
    session. A new dataset or split requires building a new source/version.
    """

    data: TensorData
    indices: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    evaluation_data_version: str

    def get_fold(self, index: int) -> tuple[TensorData, TensorData]:
        train, validation = self.indices[index]
        return self.data.subset_rows(train), self.data.subset_rows(validation)

    def __call__(self) -> Iterator[Tuple[TensorData, TensorData]]:
        for index in range(len(self.indices)):
            yield self.get_fold(index)


class TsInputDataSplit(TimeSeriesSplit):
    """ Perform time series splitting for cross validation on InputData structures.
    The difference between TimeSeriesSplit (sklearn) and TsInputDataSplit can be
    demonstrated by an example:
    The time series [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] must be splitted into 3
    parts, where the size of each fold for validation will be 2 elements.
    TimeSeriesSplit (return indices)
        train - [0, 1, 2, 3] test - [4, 5]
        train - [0, 1, 2, 3, 4, 5] test - [6, 7]
        train - [0, 1, 2, 3, 4, 5, 6, 7] test - [8, 9]
    TsInputDataSplit (return values of time series)
        train - [1, 2, 3, 4] test - [1, 2, 3, 4, 5, 6]
        train - [1, 2, 3, 4, 5, 6] test - [1, 2, 3, 4, 5, 6, 7, 8]
        train - [1, 2, 3, 4, 5, 6, 7, 8] test - [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    """

    def __init__(self, n_splits: int, test_size: int):
        super().__init__(gap=0, n_splits=n_splits, test_size=test_size)

    def split(self, data: np.ndarray, *args) -> Iterator[Tuple[InputData, InputData]]:
        """ Define indexes for train and validation using
        "in-sample forecasting" algorithm

        :param data: InputData for splitting
        """

        for train_ids, test_ids in super().split(data):
            new_test_ids = np.hstack((train_ids, test_ids))
            yield train_ids, new_test_ids


def cv_generator(data: Union[InputData, MultiModalData],
                 cv_folds: int,
                 shuffle: bool = False,
                 random_seed: int = 42,
                 stratify: bool = True,
                 validation_blocks: Optional[int] = None) -> Iterator[Tuple[Union[InputData, MultiModalData],
                                                                            Union[InputData, MultiModalData]]]:
    """ The function for splitting data into a train and test samples
        for cross validation. The function return a generator of tuples,
        consisting of a pair of train, test.

    :param data: data for train and test splitting
    :param shuffle: is data need shuffle
    :param cv_folds: number of folds
    :param random_seed: random seed for shuffle
    :param stratify: `True` to make stratified samples for classification task
    :param validation_blocks: validation blocks for timeseries data,

    :return Iterator[Tuple[Union[InputData, MultiModalData],
                           Union[InputData, MultiModalData]]]: return split train/test data
    """

    # Define base class for generate cv folds
    retain_first_target = False
    if data.task.task_type is TaskTypesEnum.ts_forecasting:
        horizon = data.task.task_params.forecast_length * validation_blocks
        kf = TsInputDataSplit(n_splits=cv_folds, test_size=horizon)
        # for multi_ts use first target column as main target
        retain_first_target = True
    elif data.task.task_type is TaskTypesEnum.classification and stratify:
        kf = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                             random_state=random_seed)
    else:
        kf = KFold(n_splits=cv_folds, shuffle=shuffle,
                   random_state=random_seed)

    # Split
    for train_ids, test_ids in kf.split(data.target, data.target):
        train_data = _split_input_data_by_indexes(data, train_ids)
        test_data = _split_input_data_by_indexes(
            data, test_ids, retain_first_target=retain_first_target)
        yield train_data, test_data
