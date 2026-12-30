from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from fedot.api.api_utils.assumptions.memory_safety import bounded_population_size, memory_safe_operations
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.preprocessing.data_types import TYPE_TO_ID


def _classification_data(n_rows=20, n_columns=4, n_classes=4):
    return TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.table,
                      torch.ones((n_rows, n_columns), dtype=torch.float32),
                      target=torch.arange(n_rows)[:, None] % n_classes, idx=np.arange(n_rows))


def test_large_multiclass_restricts_model_candidates_but_keeps_other_operations(monkeypatch):
    from fedot.api.api_utils.assumptions import memory_safety

    monkeypatch.setattr(memory_safety, 'MAX_MULTICLASS_TREE_WORK', 100)
    data = _classification_data()
    choices = ['scaling', 'lgbm', 'catboost', 'xgboost', 'rf', 'knn', 'logit']
    assert memory_safe_operations(data, choices) == ['scaling', 'lgbm', 'logit']
    assert choices == ['scaling', 'lgbm', 'catboost', 'xgboost', 'rf', 'knn', 'logit']


def test_population_adapts_to_measured_fit_without_increasing_budget():
    assert bounded_population_size(20, n_jobs=8, composing_seconds=1944, estimated_fit_seconds=407) == 10
    assert bounded_population_size(6, n_jobs=8, composing_seconds=1944, estimated_fit_seconds=407) == 6
    assert bounded_population_size(20, n_jobs=8, composing_seconds=1944, estimated_fit_seconds=0) == 20


@pytest.mark.parametrize('n_classes,operations', [(2, ['lgbm', 'catboost']), (4, ['catboost'])])
def test_memory_safety_preserves_small_or_explicitly_restricted_search(monkeypatch, n_classes, operations):
    from fedot.api.api_utils.assumptions import memory_safety

    monkeypatch.setattr(memory_safety, 'MAX_MULTICLASS_TREE_WORK', 100)
    assert memory_safe_operations(_classification_data(n_classes=n_classes), operations) is operations


@pytest.mark.parametrize('max_arity', [None, 3])
def test_composer_keeps_best_quality_search_and_tuning_for_large_multiclass(monkeypatch, max_arity):
    from fedot.api.api_utils.assumptions import memory_safety
    from fedot.api.api_utils.assumptions.assumptions_handler import AssumptionsHandler
    from fedot.api.api_utils.api_composer import ApiComposer
    from fedot.api.api_utils.params import ApiParams
    from fedot.api.time import ApiTime

    monkeypatch.setattr(memory_safety, 'MAX_MULTICLASS_TREE_WORK', 100)

    @contextmanager
    def measured_initial_fit(timer, n_folds):
        yield
        timer.assumption_fit_spend_time_single_fold = timedelta(seconds=81.4)
        timer.assumption_fit_spend_time = timedelta(seconds=407)

    monkeypatch.setattr(ApiTime, 'launch_assumption_fit', measured_initial_fit)
    pipeline = Mock()
    pipeline.root_node.operation.operation_type = 'lgbm'
    monkeypatch.setattr(AssumptionsHandler, 'propose_assumptions',
                        lambda self, initial_assumption, available_operations, **kwargs: [pipeline])
    monkeypatch.setattr(AssumptionsHandler, 'fit_assumption_and_check_correctness',
                        lambda self, pipeline, **kwargs: pipeline)
    monkeypatch.setattr(AssumptionsHandler, 'load_operations', lambda self, pipeline: None)
    params = ApiParams({'preset': 'best_quality', 'with_tuning': True, 'max_arity': max_arity,
                        'available_operations': ['scaling', 'lgbm', 'catboost', 'knn', 'logit'],
                        'use_operations_cache': False, 'use_preprocessing_cache': False,
                        'use_predictions_cache': False}, 'classification', timeout=54, n_jobs=8)
    composer = ApiComposer(params, ['roc_auc'])
    composer.timer = ApiTime(time_for_automl=54, with_tuning=True)
    assumptions, _ = composer.propose_and_fit_initial_assumption(_classification_data())

    assert assumptions[0].root_node.operation.operation_type == 'lgbm'
    assert params['max_arity'] == 1
    assert params['pop_size'] == bounded_population_size(
        population=20,
        n_jobs=params.n_jobs,
        composing_seconds=composer.timer.timedelta_composing.total_seconds(),
        estimated_fit_seconds=407,
    )
    assert composer.timer.timeout_for_composing == pytest.approx(21.6)
    assert composer.composition_evaluation_timeout.total_seconds() == pytest.approx(777.6)
    assert composer.timer.have_time_for_composing(params['pop_size'], params.n_jobs)
    assert params['with_tuning'] is True
    assert params['preset'] == 'best_quality'
    assert 'catboost' not in params['available_operations']


def test_integer_columns_with_unseen_missing_values_stay_imputable():
    from fedot.utilities.memory import reduce_mem_usage

    data = np.array([[1.0, 5.0], [np.nan, 6.0], [np.inf, 7.0]])
    result = reduce_mem_usage(data, np.array([TYPE_TO_ID[int], TYPE_TO_ID[int]]))

    assert result.iloc[:, 0].dtype == np.float32
    assert result.iloc[:, 1].dtype == np.int8
    assert np.isnan(result.iloc[1, 0])
    assert np.isnan(result.iloc[2, 0])


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg'])
def test_catboost_tuning_bounds_histograms_and_leaf_counts(operation):
    from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace

    parameters = PipelineSearchSpace().get_parameters_dict()[operation]
    assert parameters['max_bin']['sampling-scope'] == [16, 255]
