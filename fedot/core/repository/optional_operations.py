"""Lightweight availability checks: do not import the Dask runtime during discovery."""
from importlib.metadata import PackageNotFoundError, version

from packaging.specifiers import SpecifierSet


_DASK_VERSIONS = SpecifierSet('>=2025.1.0,<2026.0.0')


def dask_pca_available() -> bool:
    try:
        return all(version(package) in _DASK_VERSIONS for package in ('dask', 'dask-ml'))
    except PackageNotFoundError:
        return False


def require_dask_pca() -> None:
    if not dask_pca_available():
        raise ImportError("dask_pca requires compatible Dask and Dask-ML versions. Install 'fedot[dask]'.")
