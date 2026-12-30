import pytest

from fedot.core.repository.operation_migration_rules import (
    operation_migration_hint,
    plan_template_nodes_migration,
)


def node(operation_id, operation_type, nodes_from=(), **fields):
    return {'operation_id': operation_id, 'operation_type': operation_type, 'nodes_from': list(nodes_from), **fields}


def test_template_without_removed_operations_is_unchanged():
    nodes = [node(0, 'rf', [1]), node(1, 'scaling')]

    migration = plan_template_nodes_migration(nodes, has_fitted_operations=True)

    assert migration.nodes == tuple(nodes)
    assert migration.removed_operations == ()


def test_removed_encoders_are_dropped_and_children_are_reconnected_to_their_parents():
    nodes = [node(0, 'rf', [1, 2, 4]),
             node(1, 'one_hot_encoding', [3]),
             node(2, 'label_encoding', [1]),
             node(3, 'scaling'),
             node(4, 'one_hot_encoding')]

    migration = plan_template_nodes_migration(nodes, has_fitted_operations=False)

    assert migration.removed_operations == ('label_encoding', 'one_hot_encoding')
    assert [item['operation_id'] for item in migration.nodes] == [0, 3]
    assert migration.nodes[0]['nodes_from'] == [3]
    assert migration.nodes[1]['nodes_from'] == []
    assert nodes[0]['nodes_from'] == [1, 2, 4]


def test_fitted_template_with_removed_encoder_is_rejected():
    nodes = [node(0, 'rf', [1], fitted_operation_path='fitted_operations/operation_0.pkl'),
             node(1, 'one_hot_encoding')]

    with pytest.raises(ValueError, match='refit'):
        plan_template_nodes_migration(nodes, has_fitted_operations=True)


def test_removed_encoder_as_root_is_rejected():
    with pytest.raises(ValueError, match='root'):
        plan_template_nodes_migration([node(0, 'label_encoding')], has_fitted_operations=False)


@pytest.mark.parametrize('operation_type', ['one_hot_encoding', 'label_encoding', 'simple_imputation'])
def test_removed_and_narrowed_operations_have_migration_hints(operation_type):
    assert 'preprocessing' in operation_migration_hint(operation_type)


def test_supported_operation_has_no_migration_hint():
    assert operation_migration_hint('scaling') is None
