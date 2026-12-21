from dataclasses import dataclass
from enum import Enum
from typing import Optional

from fedot.core.data.tensor_data import TensorData
from fedot.core.optimisers.objective.data_objective_eval import TensorDataSource
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter


class ComposerDataSourceMode(Enum):
    internal_split = 'internal_split'
    external_holdout = 'external_holdout'


@dataclass(frozen=True)
class ComposerTensorDataSourceContext:
    mode: ComposerDataSourceMode
    data_producer: TensorDataSource
    validation_blocks: Optional[int]


def build_evaluation_data_splitter(cv_folds: Optional[int], validation_blocks: Optional[int] = None,
                                   random_seed: int = 42) -> DataSourceSplitter:
    """Candidate validation split shared by the composer and the tuner.

    Both must score pipelines on the same kind of folds: shuffled (time series
    stay ordered), stratified for classification.
    """
    return DataSourceSplitter(cv_folds, validation_blocks=validation_blocks, shuffle=True, random_seed=random_seed)


def build_internal_composer_tensor_data_source_context(
        train_data: TensorData,
        cv_folds: Optional[int],
        random_seed: int = 42) -> ComposerTensorDataSourceContext:
    data_splitter = build_evaluation_data_splitter(cv_folds, random_seed=random_seed)
    data_producer = data_splitter.build(train_data)
    return ComposerTensorDataSourceContext(
        mode=ComposerDataSourceMode.internal_split,
        data_producer=data_producer,
        validation_blocks=data_splitter.validation_blocks,
    )


def build_external_holdout_composer_tensor_data_source_context(
        train_data: TensorData,
        validation_data: TensorData) -> ComposerTensorDataSourceContext:
    return ComposerTensorDataSourceContext(
        mode=ComposerDataSourceMode.external_holdout,
        data_producer=DataSourceSplitter.build_holdout_producer_from_split(train_data, validation_data),
        validation_blocks=None,
    )
