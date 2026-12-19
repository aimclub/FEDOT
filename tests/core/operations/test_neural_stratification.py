import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from fedot.core.operations.implementations.models.neural import (
    FTTransformerClassifier,
    FTTransformerRegressor,
    ResNetClassifier,
    ResNetRegressor,
    TabMClassifier,
    TabMRegressor,
)
from fedot.core.operations.operation_parameters import OperationParameters


CLASSIFIERS = [TabMClassifier, FTTransformerClassifier, ResNetClassifier]
REGRESSORS = [TabMRegressor, FTTransformerRegressor, ResNetRegressor]


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS)
@pytest.mark.parametrize('val_fraction', [0.1, 0.2, 0.5, 0.8, 0.99])
def test_stratified_split_balanced_small_dataset(model_class, val_fraction):
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 0, 1, 1, 2, 2])
    model = model_class(OperationParameters(val_fraction=val_fraction, random_state=42))

    X_train, X_val, y_train, y_val = model._train_val_split(X, y)

    assert len(X_train) == len(X_val) == 3
    assert set(y_train) == set(y_val) == set(y)
    assert set(X_train[:, 0]).isdisjoint(X_val[:, 0])
    assert set(X_train[:, 0]) | set(X_val[:, 0]) == set(X[:, 0])
    np.testing.assert_array_equal(y_train, y[X_train[:, 0] // 2])
    np.testing.assert_array_equal(y_val, y[X_val[:, 0] // 2])


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS)
def test_stratified_split_preserves_feasible_size_and_seed(model_class):
    X = np.arange(60).reshape(30, 2)
    y = np.repeat([0, 1, 2], 10)
    model = model_class(OperationParameters(val_fraction=0.2, random_state=42))

    actual = model._train_val_split(X, y)
    expected = train_test_split(X, y, test_size=6, random_state=42, stratify=y)

    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS)
def test_split_keeps_unstratified_fallback_for_singleton_class(model_class):
    X = np.arange(10).reshape(5, 2)
    y = np.array([0, 0, 0, 0, 1])
    model = model_class(OperationParameters(val_fraction=0.4, random_state=42))

    actual = model._train_val_split(X, y)
    expected = train_test_split(X, y, test_size=2, random_state=42)

    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.unit
@pytest.mark.parametrize('model_class', REGRESSORS)
def test_regression_split_preserves_size_and_seed(model_class):
    X = np.arange(12).reshape(6, 2)
    y = np.linspace(0, 1, len(X))
    model = model_class(OperationParameters(val_fraction=0.8, random_state=42))

    actual = model._train_val_split(X, y)
    expected = train_test_split(X, y, test_size=5, random_state=42)

    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.unit
@pytest.mark.parametrize('model_class', CLASSIFIERS + REGRESSORS)
@pytest.mark.parametrize('n_samples', [0, 1])
def test_split_requires_two_samples(model_class, n_samples):
    X = np.zeros((n_samples, 2))
    y = np.zeros(n_samples)
    model = model_class(OperationParameters(random_state=42))

    with pytest.raises(ValueError, match='At least two samples'):
        model._train_val_split(X, y)
