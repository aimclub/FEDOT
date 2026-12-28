import pytest
import torch

from fedot.validation.errors import FedotValidationError
from fedot.api.api_utils.api_params_rules import (
    OperationsExecutionScope,
    resolve_operations_execution_scope,
    build_label_encoded_preset_name,
    merge_param_recommendations,
    normalize_timeout_and_generations,
    resolve_task,
    should_update_available_operations,
)
from fedot.core.constants import AUTO_PRESET_NAME, DEFAULT_FORECAST_LENGTH
from fedot.core.repository.tasks import TaskTypesEnum, TsForecastingParams


def test_resolve_task_adds_default_ts_params_and_warning():
    resolution = resolve_task('ts_forecasting', None)

    assert resolution.task.task_type == TaskTypesEnum.ts_forecasting
    assert isinstance(resolution.task.task_params, TsForecastingParams)
    assert resolution.task.task_params.forecast_length == DEFAULT_FORECAST_LENGTH
    assert resolution.warning_message is not None


def test_resolve_task_rejects_unknown_problem():
    with pytest.raises(FedotValidationError, match='Wrong type name of the given task'):
        resolve_task('clustering', None)


def test_normalize_timeout_and_generations_handles_infinite_and_default_cases():
    infinite_resolution = normalize_timeout_and_generations(-1, 5)
    finite_resolution = normalize_timeout_and_generations(10, None)

    assert infinite_resolution.timeout is None
    assert infinite_resolution.num_of_generations == 5
    assert finite_resolution.timeout == 10
    assert finite_resolution.num_of_generations == 10000


def test_normalize_timeout_and_generations_rejects_invalid_values():
    with pytest.raises(FedotValidationError, match='num_of_generations'):
        normalize_timeout_and_generations(None, None)

    with pytest.raises(FedotValidationError, match='invalid "timeout" value'):
        normalize_timeout_and_generations(0, 5)


def test_small_preset_and_recommendation_helpers_are_deterministic():
    assert build_label_encoded_preset_name('fast_train') == 'fast_train*tree'
    assert build_label_encoded_preset_name(None) == '*tree'
    assert should_update_available_operations(AUTO_PRESET_NAME) is False
    assert should_update_available_operations('fast_train') is True
    assert merge_param_recommendations(
        {'a': 1}, {'b': 2, 'a': 3}) == {'a': 3, 'b': 2}


def _tensor_data(target):
    from fedot.core.data.tensor_data.tensor_data import TensorData
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task

    return TensorData(features=torch.zeros(4, 2), target=target, idx=torch.arange(4),
                      task=Task(TaskTypesEnum.regression), data_type=DataTypesEnum.tabular, numerical_idx=[0, 1])


@pytest.mark.parametrize('target,expected', [
    (torch.zeros(4), OperationsExecutionScope(torch.device('cpu'), False)),
    (torch.zeros(4, 2), OperationsExecutionScope(torch.device('cpu'), True)),
])
def test_operations_execution_scope_follows_tensor_data(target, expected):
    assert resolve_operations_execution_scope(_tensor_data(target)) == expected


def test_operations_execution_scope_marks_tabular_missing_values():
    data = _tensor_data(torch.zeros(4))
    data.features[1, 0] = float('nan')
    assert resolve_operations_execution_scope(data).missing_values
    assert not resolve_operations_execution_scope(_tensor_data(torch.zeros(4))).missing_values


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_operations_execution_scope_uses_the_tensor_data_device():
    scope = resolve_operations_execution_scope(_tensor_data(torch.zeros(4)).to('cuda:0'))
    assert scope.device == torch.device('cuda:0')


def test_operations_execution_scope_for_legacy_containers_is_cpu_single_output():
    assert resolve_operations_execution_scope(object()) == OperationsExecutionScope(torch.device('cpu'), False)
