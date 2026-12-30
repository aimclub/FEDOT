from functools import partial
from typing import Any, Generator, Optional, Union

from golem.core.log import default_log

from fedot.core.constants import default_data_split_ratio_by_task
from fedot.core.data.input_data.data import InputData
from fedot.core.data.split.data_split import (
    train_test_data_setup,
    train_test_tensor_data_setup,
    _are_stratification_allowed,
)
from fedot.core.data.multimodal.multi_modal import MultiModalData
from fedot.core.optimisers.objective.data_objective_eval import DataSource, TensorDataSource
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.remote.remote_evaluator import RemoteEvaluator, init_data_for_remote_execution
from fedot.core.data.split.cv_folds import TensorDataFoldSource, tensor_cv_indices
from fedot.core.data.tensor_data import TensorData
from fedot.core.caching.evaluation_context import tensor_data_identity
from fedot.core.caching.normalization import stable_hash


DEFAULT_SPLIT_SEED = 42


class DataSourceSplitter:
    """
    Splitter of data that provides generator of test-train splits.
    Can provide hold-out validation and k-fold validation.

    :param cv_folds: Number of folds on data for cross-validation.
    If provided, then cross validation is used. Otherwise, hold-out validation is used.
    :param validation_blocks: Validation blocks count.
    Applied only for time series data.
    If not provided, then value will be calculated.
    :param split_ratio: Ratio of data for splitting.
    Applied only in case of hold-out split.
    If not provided, then default split ratios will be used.
    :param shuffle: Is shuffling required for data.
    :param stratify: If True then stratification is used for samples
    :param random_seed: Random seed for shuffle.
    :param log: Log for logging.
    """

    def __init__(self,
                 cv_folds: Optional[int] = None,
                 validation_blocks: Optional[int] = None,
                 split_ratio: Optional[float] = None,
                 shuffle: bool = False,
                 stratify: bool = True,
                 random_seed: int = DEFAULT_SPLIT_SEED):
        self.cv_folds = cv_folds
        self.validation_blocks = validation_blocks
        self.split_ratio = split_ratio
        self.shuffle = shuffle
        self.stratify = stratify
        self.random_seed = random_seed
        self.log = default_log(self)

    def build(self, tensor_data: TensorData) -> TensorDataSource:
        if self.cv_folds is not None and tensor_data.task.task_type in (
                TaskTypesEnum.classification, TaskTypesEnum.regression):
            indices = tensor_cv_indices(tensor_data, self.cv_folds, shuffle=self.shuffle,
                                        stratify=self.stratify, random_seed=self.random_seed)
            version = stable_hash((tensor_data_identity(tensor_data), indices), digest_size=32)
            return TensorDataFoldSource(tensor_data, indices, version)
        self.split_ratio = self.split_ratio or default_data_split_ratio_by_task[
            tensor_data.task.task_type]
        if not 0 < self.split_ratio < 1:
            raise ValueError(
                f'split_ratio is {self.split_ratio} but should be between 0 and 1')
        if self.cv_folds is not None and tensor_data.task.task_type == TaskTypesEnum.ts_forecasting:
            raise ValueError('Time-series cross-validation requires a rolling forecast evaluator')
        train_data, test_data = train_test_tensor_data_setup(
            tensor_data, split_ratio=self.split_ratio, stratify=self.stratify, random_seed=self.random_seed,
            validation_blocks=self.validation_blocks,
            shuffle=self.shuffle and tensor_data.task.task_type is not TaskTypesEnum.ts_forecasting)
        producer = partial(DataSourceSplitter._data_producer, train_data, test_data)
        producer.evaluation_data_version = stable_hash(
            (tensor_data_identity(train_data), tensor_data_identity(test_data)),
            digest_size=32,
        )
        return producer

    @staticmethod
    def _data_producer(train_data: TensorData, test_data: TensorData):
        yield train_data, test_data

    @staticmethod
    def build_holdout_producer_from_split(train_data: TensorData, test_data: TensorData) -> DataSource:
        if RemoteEvaluator().is_enabled:
            init_data_for_remote_execution(train_data)

        return partial(DataSourceSplitter._data_producer, train_data, test_data)

    def _build_holdout_producer(self, data: InputData) -> DataSource:
        """
        Build trivial data producer for hold-out validation
        that always returns same data split. Equivalent to 1-fold validation.
        """

        train_data, test_data = train_test_data_setup(data,
                                                      split_ratio=self.split_ratio,
                                                      stratify=self.stratify,
                                                      random_seed=self.random_seed,
                                                      shuffle=self.shuffle,
                                                      validation_blocks=self.validation_blocks)

        return self.build_holdout_producer_from_split(train_data, test_data)

    def _propose_cv_folds_and_validation_blocks(self, data, expected_window_size=20):
        data_shape = data.target.shape[0]
        # first expected_window_size points should to be guaranteed for prediction at fit stage
        data_shape -= expected_window_size
        forecast_length = data.task.task_params.forecast_length
        # check that cv folds may be realized
        if self.cv_folds is not None:
            max_test_size = data_shape / (self.cv_folds + 1)
            if forecast_length > max_test_size:
                proposed_cv_folds_count = int(
                    (data_shape - forecast_length) // forecast_length)
                if proposed_cv_folds_count >= 2:
                    self.log.info((f"Cross validation  with {self.cv_folds} folds cannot be provided"
                                   f" with forecast length {data.task.task_params.forecast_length}"
                                   f" and full data length {data.target.shape[0]}."
                                   f" Cross validation folds is set to {proposed_cv_folds_count}"))
                    self.cv_folds = proposed_cv_folds_count
                else:
                    self.cv_folds = None
                    self.log.info(("Cross validation cannot be provided"
                                   f" with forecast length {data.task.task_params.forecast_length}"
                                   f" and full data length {data.target.shape[0]}."
                                   " Cross validation is switched off."))

        if self.cv_folds is None:
            test_shape = int(data_shape * (1 - self.split_ratio))
            if forecast_length > test_shape:
                self.split_ratio = 1 - forecast_length / data_shape
                self.log.info((f"Forecast length ({forecast_length}) is greater than test length"
                               f" ({test_shape}) defined by split ratio."
                               f" Split ratio is changed to {self.split_ratio}."))
            test_share = 1 - self.split_ratio
        else:
            test_share = 1 / (self.cv_folds + 1)
        self.validation_blocks = int(
            data_shape * test_share // forecast_length)
