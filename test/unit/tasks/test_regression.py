import numpy as np
import pytest
from sklearn.datasets import make_regression

from fedot import Fedot, create_data
from fedot.core.composer.metrics import root_mean_squared_error
from fedot.core.data.input_data.data import InputData
from fedot.core.data.split.data_split import train_test_data_setup
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from dataclasses import replace
from test.unit.composer.test_metrics import data_setup  # noqa


def check_predict_correct(pipeline, data):
    return np.allclose(pipeline.predict(data).predict, pipeline.predict(replace(data, target=None)).predict)


def split_regression_data(data):
    train, test = train_test_data_setup(data)
    training = create_data(train.features, target=train.target, task='regression')
    return training, create_data(test.features, target=test.target, from_data=training)


def get_simple_composer_params() -> dict:
    params = {'max_depth': 2,
              'max_arity': 3,
              'pop_size': 2,
              'num_of_generations': 2,
              'with_tuning': True,
              'preset': 'fast_train',
              'show_progress': False}
    return params


def generate_pipeline() -> Pipeline:
    node_scaling = PipelineNode('scaling')
    node_lasso = PipelineNode('lasso', nodes_from=[node_scaling])
    node_ridge = PipelineNode('ridge', nodes_from=[node_scaling])
    node_root = PipelineNode('linear', nodes_from=[node_lasso, node_ridge])
    pipeline = Pipeline(node_root)
    return pipeline


def get_synthetic_regression_data(n_samples=1000, n_features=10, random_state=None) -> InputData:
    synthetic_data = make_regression(
        n_samples=n_samples, n_features=n_features, random_state=random_state)
    input_data = InputData(idx=np.arange(0, len(synthetic_data[1])),
                           features=synthetic_data[0],
                           target=synthetic_data[1].reshape((-1, 1)),
                           task=Task(TaskTypesEnum.regression),
                           data_type=DataTypesEnum.table)
    return input_data


def get_rmse_value(pipeline: Pipeline, train_data: InputData, test_data: InputData) -> (float, float):
    train_pred = pipeline.predict(train_data)
    test_pred = pipeline.predict(test_data)
    rmse_value_test = root_mean_squared_error(
        y_true=test_data.target, y_pred=test_pred.predict)
    rmse_value_train = root_mean_squared_error(
        y_true=train_data.target, y_pred=train_pred.predict)

    return rmse_value_train, rmse_value_test


def test_regression_pipeline_fit_predict_correct():
    data = get_synthetic_regression_data()

    pipeline = generate_pipeline()
    train_data, test_data = split_regression_data(data)

    pipeline.fit(train_data)
    _, rmse_on_test = get_rmse_value(pipeline, train_data, test_data)

    rmse_threshold = np.std(data.target) * 0.05
    assert rmse_on_test < rmse_threshold
    assert check_predict_correct(pipeline, train_data)


def test_regression_pipeline_with_data_operation_fit_predict_correct():
    data = get_synthetic_regression_data()
    train_data, test_data = split_regression_data(data)

    #           linear
    #       /           \
    #     ridge          |
    #       |            |
    # ransac_lin_reg   lasso
    #        \         /
    #          scaling
    node_scaling = PipelineNode('scaling')
    node_ransac = PipelineNode('ransac_lin_reg', nodes_from=[node_scaling])
    node_lasso = PipelineNode('lasso', nodes_from=[node_scaling])
    node_ridge = PipelineNode('ridge', nodes_from=[node_ransac])
    node_root = PipelineNode('linear', nodes_from=[node_lasso, node_ridge])
    pipeline = Pipeline(node_root)

    pipeline.fit(train_data)
    results = pipeline.predict(test_data)

    assert results.predict.shape == (len(test_data.target),)
    assert check_predict_correct(pipeline, train_data)


@pytest.mark.parametrize('data_setup', ['multitarget'], indirect=True)
def test_multi_target_regression_composing_correct(data_setup):
    # Load simple dataset for multi-target
    train, test, _, _ = data_setup

    problem = 'regression'
    timeout = 0.1
    simple_composer_params = get_simple_composer_params()

    automl_model = Fedot(problem=problem, timeout=timeout,
                         **simple_composer_params)
    training = automl_model.create_data(train.features, target=train.target)
    automl_model.fit(training)
    prediction = automl_model.predict(automl_model.create_data(test.features, from_data=training))
    assert prediction.predict.shape == test.target.shape
