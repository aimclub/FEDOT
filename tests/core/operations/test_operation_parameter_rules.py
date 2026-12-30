import pytest

from fedot.core.operations.operation_parameter_rules import (
    canonicalize_aliases,
    collect_changed_keys,
    merge_operation_default_params,
    parameter_aliases,
    resolve_setdefault_value,
)
from fedot.core.operations.operation_parameters import get_default_params
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace


def test_operation_parameter_rules_merge_defaults_and_track_changes():
    merged = merge_operation_default_params({'a': 1, 'b': 2}, {'b': 3, 'c': 4})
    changed_keys = collect_changed_keys(
        {'a': 1, 'b': 2}, {'a': 1, 'b': 3, 'd': 4}, ())

    assert merged == {'a': 1, 'b': 3, 'c': 4}
    assert changed_keys == ('b', 'd')


@pytest.mark.parametrize('name', ['od_wait', 'early_stopping_rounds'])
@pytest.mark.parametrize('value', [None, 17])
def test_explicit_alias_replaces_default_under_canonical_name_without_mutating_inputs(name, value):
    defaults = {'early_stopping_rounds': 100, 'depth': 4}
    passed = {name: value}
    result = merge_operation_default_params(defaults, passed, (('early_stopping_rounds', 'od_wait'),))
    assert result == {'depth': 4, 'early_stopping_rounds': value}
    assert defaults == {'early_stopping_rounds': 100, 'depth': 4}
    assert passed == {name: value}


def test_user_alias_is_canonicalized_so_tuner_update_replaces_it():
    groups = (('num_trees', 'iterations'),)
    merged = merge_operation_default_params({'num_trees': 3000}, {'iterations': 50}, groups)
    assert merged == {'num_trees': 50}
    # Tuners write search-space (canonical) names over already merged node parameters.
    assert merge_operation_default_params({'num_trees': 3000}, {**merged, 'num_trees': 70}, groups) == {
        'num_trees': 70}


def test_canonicalize_aliases_keeps_unrelated_parameters():
    assert canonicalize_aliases({'border_count': 16, 'eta': 0.1}, (('max_bin', 'border_count'),)) == {
        'max_bin': 16, 'eta': 0.1}


@pytest.mark.parametrize('operation', ['catboost', 'catboostreg', 'catboost/custom'])
def test_catboost_alias_groups_are_canonical_under_default_and_search_space_names(operation):
    canonical = {group[0] for group in parameter_aliases(operation)}
    base_operation = operation.split('/')[0]
    tuned = set(PipelineSearchSpace().parameters_per_operation[base_operation])
    assert tuned <= canonical
    synonyms = {name for group in parameter_aliases(operation) for name in group[1:]}
    assert not synonyms & (tuned | set(get_default_params(base_operation)))
    assert parameter_aliases('rf') == ()


def test_explicit_aliases_fail_before_library_initialization():
    with pytest.raises(ValueError, match='early_stopping_rounds, od_wait'):
        merge_operation_default_params({}, {'early_stopping_rounds': 10, 'od_wait': 20},
                                       (('early_stopping_rounds', 'od_wait'),))


def test_operation_parameter_rules_resolve_setdefault_value_explicitly():
    existing_value, should_update_existing = resolve_setdefault_value({
                                                                      'a': 1}, 'a', 2)
    missing_value, should_update_missing = resolve_setdefault_value({
                                                                    'a': 1}, 'b', 3)

    assert existing_value == 1
    assert should_update_existing is False
    assert missing_value == 3
    assert should_update_missing is True
