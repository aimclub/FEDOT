from typing import Dict, Iterable, Tuple


# CatBoost synonyms (``catboost.core._process_synonyms_groups``) of parameters set by defaults or tuned by the search
# space. The first name is the one used there, so a user synonym is renamed to it and a tuner update replaces the value
# instead of adding a conflicting synonym.
_CATBOOST_PARAMETER_ALIASES = (
    ('num_trees', 'iterations', 'n_estimators', 'num_boost_round'),
    ('max_bin', 'border_count'),
    ('early_stopping_rounds', 'od_wait'),
    ('learning_rate', 'eta'),
    ('max_depth', 'depth'),
    ('colsample_bylevel', 'rsm'),
    ('l2_leaf_reg', 'reg_lambda'),
    ('min_data_in_leaf', 'min_child_samples'),
)

PARAMETER_ALIASES_BY_OPERATION: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    'catboost': _CATBOOST_PARAMETER_ALIASES,
    'catboostreg': _CATBOOST_PARAMETER_ALIASES,
}


def parameter_aliases(operation_type: str) -> Tuple[Tuple[str, ...], ...]:
    """Alias groups of an operation; a custom ``/suffix`` of the operation id is ignored."""
    return PARAMETER_ALIASES_BY_OPERATION.get(operation_type.split('/')[0], ())


def canonicalize_aliases(parameters: Dict, alias_groups: Iterable[Tuple[str, ...]] = ()) -> Dict:
    """Rename aliased parameters to the canonical (first) name of their group."""
    canonical = dict(parameters or {})
    for aliases in alias_groups:
        present = [name for name in aliases if name in canonical]
        if len(present) > 1:
            raise ValueError(f'Pass only one parameter from the alias group: {", ".join(aliases)}')
        if present:
            canonical[aliases[0]] = canonical.pop(present[0])
    return canonical


def merge_operation_default_params(default_parameters: Dict, passed_parameters: Dict,
                                   alias_groups: Iterable[Tuple[str, ...]] = ()) -> Dict:
    """Merge defaults and explicit parameters after renaming aliases to their canonical names."""
    alias_groups = tuple(alias_groups)
    return {
        **canonicalize_aliases(default_parameters, alias_groups),
        **canonicalize_aliases(passed_parameters, alias_groups),
    }


def collect_changed_keys(current_parameters: Dict, updated_parameters: Dict,
                         existing_changed_keys: Iterable[str]) -> Tuple[str, ...]:
    changed_keys = list(existing_changed_keys)
    for key, value in updated_parameters.items():
        if key not in changed_keys and current_parameters.get(key) != value:
            changed_keys.append(key)
    return tuple(changed_keys)


def resolve_setdefault_value(current_parameters: Dict, key, value):
    if key in current_parameters:
        return current_parameters[key], False
    return value, True
