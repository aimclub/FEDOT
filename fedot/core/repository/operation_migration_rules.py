"""Migration rules for operations removed or narrowed by the TensorData runtime.

Categorical encoding is part of obligatory preprocessing, so the former
``one_hot_encoding``/``label_encoding`` nodes have no TensorData counterpart:
saved pipeline structures drop them on load. ``simple_imputation`` remains a
time-series operation; tabular imputation belongs to obligatory preprocessing
or ``optional_preprocessing``.
"""
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

REMOVED_ENCODING_OPERATIONS = frozenset({'one_hot_encoding', 'label_encoding'})

_ENCODING_HINT = ('categorical features are encoded by obligatory preprocessing; '
                  'remove the node from the pipeline')
_OPERATION_MIGRATION_HINTS = {
    'one_hot_encoding': _ENCODING_HINT,
    'label_encoding': _ENCODING_HINT,
    'simple_imputation': ('simple_imputation is supported only for ts_forecasting; tabular gaps are filled by '
                          'obligatory preprocessing or by optional_preprocessing(imputation_method=...)'),
}


def operation_migration_hint(operation_type: str) -> Optional[str]:
    """Return how to replace a removed or narrowed operation, if it is one."""
    return _OPERATION_MIGRATION_HINTS.get(operation_type)


@dataclass(frozen=True)
class TemplateNodesMigration:
    """Pipeline template nodes after removed encoding nodes were dropped."""

    nodes: Tuple[Dict[str, Any], ...]
    removed_operations: Tuple[str, ...]


def plan_template_nodes_migration(nodes: Sequence[Mapping[str, Any]],
                                  has_fitted_operations: bool) -> TemplateNodesMigration:
    """Drop removed encoding nodes and connect their children to the nodes' parents.

    Only pipeline structures are migrated: downstream fitted operations were
    trained on the removed encoder output, so a fitted pipeline is rejected.

    Args:
        nodes: ``nodes`` of a pipeline template JSON.
        has_fitted_operations: whether the template is loaded with fitted operations.
    """
    removed = {node['operation_id']: node for node in nodes
               if node['operation_type'] in REMOVED_ENCODING_OPERATIONS}
    if not removed:
        return TemplateNodesMigration(tuple(dict(node) for node in nodes), ())

    removed_operations = tuple(sorted({node['operation_type'] for node in removed.values()}))
    if has_fitted_operations:
        raise ValueError(f'Fitted pipelines with removed operations {list(removed_operations)} can not be loaded: '
                         f'{_ENCODING_HINT}, then refit the pipeline.')
    if 0 in removed:
        raise ValueError(f'Pipeline root operation {removed[0]["operation_type"]} was removed: {_ENCODING_HINT}.')

    def kept_parents(parent_ids: Sequence[int]) -> Tuple[int, ...]:
        resolved = []
        for parent_id in parent_ids:
            replacement = kept_parents(removed[parent_id]['nodes_from']) if parent_id in removed else (parent_id,)
            resolved.extend(item for item in replacement if item not in resolved)
        return tuple(resolved)

    migrated = tuple({**node, 'nodes_from': list(kept_parents(node['nodes_from']))}
                     for node in nodes if node['operation_id'] not in removed)
    return TemplateNodesMigration(migrated, removed_operations)
