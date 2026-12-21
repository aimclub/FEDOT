import numpy as np
import pytest

from fedot.api.create_data import create_data
from fedot.core.operations.operation_parameters import OperationParameters, get_default_params
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace


def test_params_keeper_update():
    params = {'a': 1, 'b': 2, 'c': 3}
    keeper = OperationParameters(**params)
    new_params = {'a': 1, 'b': 3, 'd': 4}
    keeper.update(**new_params)
    expected_params = {'a': 1, 'b': 3, 'c': 3, 'd': 4}
    actual_params = keeper.to_dict()
    changed_params = keeper.changed_parameters.keys()
    assert actual_params == expected_params
    assert 'a' not in changed_params
    assert 'b' in changed_params
    assert 'd' in changed_params


def test_params_keeper_get():
    params = {'a': 1, 'b': 2, 'c': 3}
    keeper = OperationParameters(**params)
    a = keeper.get('a')
    b = keeper.get('b', -1)
    d = keeper.get('d', 5)
    assert a == 1
    assert b == 2
    assert d == 5


def test_params_keeper_setdefault_and_defaults_from_repository():
    keeper = OperationParameters(alpha=1.0)
    existing_value = keeper.setdefault('alpha', 2.0)
    missing_value = keeper.setdefault('beta', 3.0)
    default_params = get_default_params('ridge')
    merged_keeper = OperationParameters.from_operation_type(
        'ridge', alpha=0.75)

    assert existing_value == 1.0
    assert missing_value == 3.0
    assert keeper.get('beta') == 3.0
    assert merged_keeper.get('alpha') == 0.75
    assert set(default_params).issubset(set(merged_keeper.to_dict()))


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg', 'catboost/1'])
def test_catboost_legacy_alias_overrides_default_and_survives_repeated_merging(operation):
    params = OperationParameters.from_operation_type(operation, od_wait=17, od_type='IncToDec', od_pval=0.1)
    assert params.get('early_stopping_rounds') == 17
    assert 'od_wait' not in params.keys()
    assert params.get('od_type') == 'IncToDec'
    repeated = OperationParameters.from_operation_type(operation, **params.to_dict())
    assert repeated.to_dict() == params.to_dict()


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg'])
@pytest.mark.parametrize('passed, expected', [
    ({'num_trees': 50}, {'num_trees': 50, 'max_bin': 32}),
    ({'iterations': 50}, {'num_trees': 50, 'max_bin': 32}),
    ({'max_bin': 16}, {'num_trees': 3000, 'max_bin': 16}),
    ({'border_count': 16}, {'num_trees': 3000, 'max_bin': 16}),
])
def test_catboost_size_aliases_override_defaults_under_default_names(operation, passed, expected):
    params = OperationParameters.from_operation_type(operation, **passed).to_dict()
    assert {name: params[name] for name in expected} == expected
    assert not {'iterations', 'border_count', 'n_estimators', 'num_boost_round'} & set(params)


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg'])
def test_catboost_search_space_names_merge_with_defaults_and_fit(operation):
    """Regression: tuner trials used to fail on num_trees/iterations, max_bin/border_count and max_leaves."""
    space = PipelineSearchSpace().parameters_per_operation[operation]
    # Valid only with Lossguide/Depthwise grow policies, which the flat space cannot express.
    assert not {'max_leaves', 'min_data_in_leaf'} & set(space)
    node = PipelineNode(operation, params={'iterations': 30})
    node.parameters = {**node.parameters, 'num_trees': 20, 'max_bin': 16, 'max_depth': 3}
    params = node.parameters
    assert params['num_trees'] == 20 and params['max_bin'] == 16 and 'iterations' not in params
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 3))
    target = (features[:, 0] > 0).astype(int) if operation == 'catboost' else features[:, 0]
    data = create_data(features, target=target, task='classification' if operation == 'catboost' else 'regression')
    Pipeline(node).fit(data)


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg'])
def test_catboost_defaults_keep_patience_and_best_model_selection(operation):
    params = OperationParameters.from_operation_type(operation)
    assert params.get('early_stopping_rounds') == 100
    assert 'od_wait' not in params.keys()
    assert 'od_type' not in params.keys()
    assert params.get('use_eval_set') is True
    assert params.get('use_best_model') is True


@pytest.mark.parametrize('operation', ['xgboost', 'xgboostreg'])
def test_xgboost_default_matches_previous_effective_categorical_setting(operation):
    assert OperationParameters.from_operation_type(operation).get('enable_categorical') is False
    assert OperationParameters.from_operation_type(operation, enable_categorical=True).get('enable_categorical') is True
