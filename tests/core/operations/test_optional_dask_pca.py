from importlib.metadata import PackageNotFoundError

import pytest

from fedot.core.operations.factory import OperationFactory
from fedot.core.repository import optional_operations
from fedot.core.repository.operation_types_repository import OperationTypesRepository, create_repository_path


@pytest.mark.parametrize('dask,ml,available', [
    (None, None, False),
    ('2025.2.0', None, False),
    ('2024.4.2', '2025.1.0', False),
    ('2025.2.0', '2026.1.0', False),
    ('2025.2.0', '2025.1.0', True),
])
def test_dask_discovery_requires_both_supported_packages(monkeypatch, dask, ml, available):
    def version(name):
        value = {'dask': dask, 'dask-ml': ml}[name]
        if value is None:
            raise PackageNotFoundError(name)
        return value

    monkeypatch.setattr(optional_operations, 'version', version)
    operations = OperationTypesRepository._initialise_repo(create_repository_path('data_operation_repository.json'))
    names = {op.id for op in operations}
    assert 'pca' in names
    assert ('dask_pca' in names) is available
    if not available:
        with pytest.raises(ImportError, match=r'fedot\[dask\]'):
            OperationFactory('dask_pca/1')


def test_bundled_industrial_namespace_is_lightweight():
    import fedot.industrial

    assert fedot.industrial.__name__ == 'fedot.industrial'
