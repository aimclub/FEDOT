"""Execution environment discovery and state carried by a fitted estimator."""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import platform
from typing import Sequence

import torch

from fedot.core.operations.operation_execution_rules import (
    ExecutionEnvironment, OperationExecutionResolution, find_operation_execution,
)
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.operation_implementation import DeviceType, ExecutionPlatform, OperationImplementationInfo


# The worker runs each fold inside its own context. Outside search, the input device wins.
cuda_operations: ContextVar[frozenset[str]] = ContextVar('cuda_operations', default=frozenset())


@dataclass(frozen=True)
class FittedOperationExecution:
    resolution: OperationExecutionResolution
    params: OperationParameters


def prepare_device_params(params: OperationParameters, device: torch.device) -> OperationParameters:
    """Bind a library's ordinary device parameter to the selected execution."""
    requested = params.get('device', 'auto')
    if requested not in (None, 'auto'):
        requested = torch.device(requested)
        if requested.type != device.type or (requested.index is not None and requested.index != device.index):
            raise ValueError(f'Model device {str(requested)!r} conflicts with selected execution {str(device)!r}. '
                             'Move TensorData to the desired device before fitting.')
    params.update(device=str(device))
    return params


def ensure_execution_device_available(device: torch.device, operation_type: str):
    """Fail clearly before restoring fitted state bound to a device this process cannot use.

    Unpickling such state otherwise fails inside the library, or aborts the process (cuML).
    """
    if device.type == DeviceType.cuda.value:
        available = torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    elif device.type == DeviceType.mps.value:
        available = torch.backends.mps.is_available()
    else:
        available = True
    if not available:
        raise RuntimeError(f'Fitted operation {operation_type!r} is bound to execution device {str(device)!r}, '
                           'which is unavailable in this environment. Load the pipeline where this device '
                           'is available, or refit it on the available device.')


def filter_available_operations(operations, task_type, data_device: torch.device, multi_output: bool = False):
    """Filter a search pool without changing its presets or creating estimators."""
    implementations = [variant for operation in operations for variant in operation.implementations]
    environment = discover_execution_environment(implementations, data_device)
    return tuple(operation for operation in operations if not operation.implementations or
                 find_operation_execution(operation, task_type, data_device, environment, multi_output) is not None)


def discover_execution_environment(implementations: Sequence[OperationImplementationInfo],
                                   data_device: torch.device) -> ExecutionEnvironment:
    """Probe only dependencies eligible for this platform and the existing tensor device.

    A real TensorData already owns storage on its device; no second hardware choice
    is necessary. Import failures make optional variants unavailable before fitting.
    Other initialization errors remain visible rather than disguising a broken setup.
    Platform and import probes are process-wide facts and are cached, so repeated
    resolution for nodes, folds and candidates does not retry failed imports.
    """
    execution_platform = current_execution_platform()
    devices = frozenset((DeviceType.cpu, DeviceType(data_device.type)))
    required = {dependency for implementation in implementations
                if (not implementation.platforms or execution_platform in implementation.platforms)
                and devices.intersection(implementation.devices)
                for dependency in implementation.requires}
    dependencies = {dependency for dependency in sorted(required) if is_dependency_importable(dependency)}

    # The strategy imports concrete estimators, not just the top-level modules.
    # Its optional-import guard may have disabled cuML even when both import above.
    if {'cuml', 'cupy'}.issubset(dependencies):
        cuml_strategy = import_module('fedot.core.operations.strategies.models.cuml')
        if not cuml_strategy.is_cuml_available():
            dependencies.discard('cuml')

    return ExecutionEnvironment(execution_platform, devices, frozenset(dependencies))


@lru_cache(maxsize=None)
def current_execution_platform() -> ExecutionPlatform:
    system = platform.system().lower()
    release = platform.release().lower()
    return (ExecutionPlatform.wsl if system == 'linux' and ('microsoft' in release or 'wsl' in release)
            else ExecutionPlatform(system))


@lru_cache(maxsize=None)
def is_dependency_importable(dependency: str) -> bool:
    try:
        import_module(dependency)
    except ImportError:
        return False
    return True
