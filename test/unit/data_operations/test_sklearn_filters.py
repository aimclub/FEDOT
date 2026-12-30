from unittest.mock import Mock

import numpy as np
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.data_operations.sklearn_filters import (
    IsolationForestRegImplementation,
    LinearRegRANSACImplementation,
    NonLinearRegRANSACImplementation
)
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def test_ransac_falls_back_to_unfiltered_data_when_inliers_ratio_is_too_low():
    data = TensorData(idx=torch.arange(5),
                      features=torch.arange(5.).reshape(-1, 1),
                      target=torch.arange(5.),
                      task=Task(TaskTypesEnum.regression),
                      data_type=DataTypesEnum.table)
    implementation = NonLinearRegRANSACImplementation(OperationParameters(residual_threshold=0.1))

    def fit_with_too_few_inliers(*args, **kwargs):
        implementation.operation.inlier_mask_ = np.array([True, False, False, False, False])

    implementation.operation.fit = Mock(side_effect=fit_with_too_few_inliers)

    implementation.fit(data)
    transformed_data = implementation.transform_for_fit(data)

    assert implementation.operation.fit.call_count == implementation.max_iter
    assert implementation.operation.inlier_mask_ is None
    torch.testing.assert_close(transformed_data.idx, data.idx)
    torch.testing.assert_close(transformed_data.features, data.features)


def _regression_data(rows: int, seed: int) -> TensorData:
    generator = torch.Generator().manual_seed(seed)
    features = torch.rand(rows, 4, generator=generator)
    target = features @ torch.tensor([1., 2., 3., 4.]) + 0.01 * torch.randn(rows, generator=generator)
    target[:5] += 10  # obvious outliers
    return TensorData(idx=torch.arange(rows), features=features, target=target,
                      task=Task(TaskTypesEnum.regression), data_type=DataTypesEnum.table)


def _fitted_ransac(data: TensorData) -> LinearRegRANSACImplementation:
    params = OperationParameters(min_samples=0.4, residual_threshold=0.5, max_trials=100, max_skips=1000,
                                 random_state=0)
    return LinearRegRANSACImplementation(params).fit(data)


def test_ransac_keeps_sklearn_consensus_set_for_fit_rows():
    data = _regression_data(50, seed=0)
    implementation = _fitted_ransac(data)

    transformed = implementation.transform_for_fit(data)

    expected_rows = torch.nonzero(torch.as_tensor(implementation.operation.inlier_mask_), as_tuple=True)[0]
    torch.testing.assert_close(transformed.idx, data.idx[expected_rows])
    assert not set(range(5)) & set(transformed.idx.tolist())


def test_ransac_recomputes_inliers_for_other_training_rows():
    """A fitted node re-fitted on new rows must not reuse the old positional mask."""
    implementation = _fitted_ransac(_regression_data(50, seed=0))
    other = _regression_data(80, seed=1)

    transformed = implementation.transform_for_fit(other)

    assert transformed.features.shape[0] == 75
    torch.testing.assert_close(transformed.idx, other.idx[5:])


def test_isolation_forest_falls_back_to_unfiltered_data_when_no_inliers_found():
    data = TensorData(idx=torch.arange(5),
                      features=torch.arange(10.).reshape(5, 2),
                      target=torch.arange(5.),
                      task=Task(TaskTypesEnum.regression),
                      data_type=DataTypesEnum.table)
    implementation = IsolationForestRegImplementation(OperationParameters())
    implementation.operation.predict = Mock(return_value=-np.ones(len(data.idx), dtype=int))

    transformed_data = implementation.transform_for_fit(data)

    torch.testing.assert_close(transformed_data.idx, data.idx)
    torch.testing.assert_close(transformed_data.features, data.features)
    torch.testing.assert_close(transformed_data.target, data.target)
