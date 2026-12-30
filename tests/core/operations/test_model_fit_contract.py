from dataclasses import replace
import pickle

import pytest
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.strategies.models.sklearn import SklearnClassificationStrategy
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum

FAST_PARAMS = {'rfr': {'n_estimators': 5}, 'xgboostreg': {'n_estimators': 5}, 'lgbmreg': {'n_estimators': 5},
               'catboostreg': {'iterations': 5}, 'rf': {'n_estimators': 5}, 'lgbm': {'n_estimators': 5}}


def make_data(target, task_type):
    features = torch.randn(len(target), 3, generator=torch.Generator().manual_seed(7))
    # numerical_idx is set explicitly: directly built TensorData does not restore column indices.
    return TensorData(features=features, target=target, idx=torch.arange(len(target)), numerical_idx=[0, 1, 2],
                      task=Task(task_type), data_type=DataTypesEnum.tabular)


@pytest.mark.parametrize('operation', ['ridge', 'linear', 'rfr', 'dtreg', 'knnreg', 'svr',
                                       'xgboostreg', 'lgbmreg', 'catboostreg'])
@pytest.mark.parametrize('target_shape', [(60,), (60, 1)])
def test_single_target_regressors_predict_one_shape(operation, target_shape):
    """Every single-target regressor predicts (N,), whatever the single-target layout."""
    target = torch.linspace(0, 1, 60).reshape(target_shape)
    data = make_data(target, TaskTypesEnum.regression)
    pipeline = Pipeline(PipelineNode(operation, params=FAST_PARAMS.get(operation, {})))
    fit_prediction = pipeline.fit(data)
    prediction = pipeline.predict(replace(data, target=None))

    assert fit_prediction.predict.shape == (60,)
    assert prediction.predict.shape == (60,)


@pytest.mark.parametrize('operation', ['rf', 'knn', 'lgbm'])
def test_multi_output_classification_with_different_class_counts_is_rejected_at_fit(operation):
    target = torch.stack((torch.arange(60) % 2, torch.arange(60) % 3), dim=1)
    data = make_data(target, TaskTypesEnum.classification)
    with pytest.raises(ValueError, match='same number of classes in every target'):
        Pipeline(PipelineNode(operation, params=FAST_PARAMS.get(operation, {}))).fit(data)


@pytest.mark.parametrize('operation', ['rf', 'mlp', 'logit'])
def test_sklearn_classifier_pickled_without_multi_target_flag_predicts_probabilities(operation):
    """Estimators pickled before the flag was stored on the fitted instance are treated as single-target."""
    data = make_data(torch.arange(60) % 3, TaskTypesEnum.classification)
    strategy = SklearnClassificationStrategy(operation, OperationParameters(**FAST_PARAMS.get(operation, {})))
    fitted = strategy.fit(data)
    expected = fitted.predict_proba(data.features.numpy())
    del fitted.is_multi_target
    legacy = pickle.loads(pickle.dumps(fitted))
    strategy.output_mode = 'default'

    prediction = strategy.predict(legacy, replace(data, target=None)).predict
    torch.testing.assert_close(prediction, torch.as_tensor(expected))
