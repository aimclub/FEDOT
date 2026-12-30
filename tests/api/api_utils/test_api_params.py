import datetime

import pytest

from fedot.api.api_utils.api_params_rules import OperationsExecutionScope
from fedot.api.api_utils.params import ApiParams
from fedot.api.api_utils.presets import OperationsPreset
from fedot.core.data.common.enums import StateEnum
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.validation.errors import FedotValidationError


def test_api_params_raises_validation_error_for_unknown_problem():
    with pytest.raises(FedotValidationError, match='Wrong type name of the given task'):
        ApiParams({}, problem='clustering')


def test_api_params_rejects_removed_gpu_preset_on_creation():
    with pytest.raises(FedotValidationError, match='gpu preset has been removed'):
        ApiParams({'preset': 'gpu'}, 'classification')


def test_api_params_normalizes_timeout_and_generations():
    params = ApiParams({'num_of_generations': 5},
                       problem='classification', timeout=-1)

    assert params.timeout is None
    assert params['num_of_generations'] == 5

    params_with_default_generations = ApiParams(
        {}, problem='classification', timeout=1)
    assert params_with_default_generations.timeout == 1
    assert params_with_default_generations['num_of_generations'] == 10000


def test_api_params_accept_and_apply_recommendations_updates_internal_mapping(monkeypatch):
    params = ApiParams({}, problem='classification', timeout=1)
    captured = {'called': False}

    def fake_change_preset(task, data_type, scope):
        captured['called'] = True
        captured['scope'] = scope

    monkeypatch.setattr(
        params, 'change_preset_for_label_encoded_data', fake_change_preset)

    params.accept_and_apply_recommendations(
        input_data=type(
            'Data', (), {'task': params.task, 'data_type': None})(),
        recommendations={'cv_folds': 3, 'label_encoded': {}},
    )

    assert captured['called'] is True
    assert captured['scope'] == OperationsExecutionScope()
    assert params['cv_folds'] == 3
    assert params['label_encoded'] == {}


def test_api_params_builds_tensor_data_config_field_on_init():
    params = ApiParams({}, problem='classification', timeout=1)

    assert params.tensor_data_config == {
        'backend_name': 'cpu',
        'use_cache': True,
    }


def test_api_params_tensor_data_config_uses_user_values_from_fedot_kwargs():
    params = ApiParams(
        {
            'tensor_data_config': {
                'backend_name': ' GPU ',
                'use_cache': False,
                'encoding_strategy': {'kind': 'label'},
            },
            'use_preprocessing_cache': True,
        },
        problem='classification',
        timeout=1,
    )

    assert params.tensor_data_config == {
        'backend_name': 'gpu',
        'use_cache': False,
        'encoding_strategy': {'kind': 'label'},
    }


def test_prepare_tensordata_creation_uses_defaults_when_config_is_missing():
    params = ApiParams({}, problem='classification', timeout=1)

    request = params.prepare_creation(target=[0, 1])

    assert request.backend_name == 'cpu'
    assert request.spec_kwargs['task'] is params.task
    assert request.spec_kwargs['state'] is StateEnum.FIT
    assert request.spec_kwargs['target'] == [0, 1]
    assert request.spec_kwargs['use_cache'] is True


def test_prepare_tensordata_creation_uses_tensor_data_config_and_predict_state():
    params = ApiParams(
        {
            'tensor_data_config': {
                'backend_name': 'gpu',
                'use_cache': False,
                'encoding_strategy': {'kind': 'label'},
            },
            'use_preprocessing_cache': True,
        },
        problem='classification',
        timeout=1,
    )

    request = params.prepare_creation(is_predict=True, trace_uuid='trace-1')

    assert request.backend_name == 'gpu'
    assert request.spec_kwargs['state'] is StateEnum.PREDICT
    assert request.spec_kwargs['use_cache'] is False
    assert request.spec_kwargs['encoding_strategy'] == {'kind': 'label'}
    assert request.spec_kwargs['task'].task_type is TaskTypesEnum.classification
    assert request.spec_kwargs['trace_uuid'] == 'trace-1'
    assert 'target' not in request.spec_kwargs


def test_prepare_tensordata_creation_requires_trace_uuid_for_predict_state():
    params = ApiParams({}, problem='classification', timeout=1)

    with pytest.raises(FedotValidationError, match='trace_uuid is required'):
        params.prepare_creation(is_predict=True)


def test_api_params_composer_requirements_receive_cv_folds():
    params = ApiParams({'cv_folds': 3}, problem='classification', timeout=1)

    params.init_composer_requirements(datetime.timedelta(minutes=1), OperationsExecutionScope())

    assert params['cv_folds'] == 3
    assert params.composer_requirements.cv_folds == 3


@pytest.mark.parametrize('operations', [None, [], ['logit']])
def test_composer_distinguishes_unset_empty_and_explicit_operation_pools(operations, monkeypatch):
    params = ApiParams({'available_operations': operations}, problem='classification', timeout=1)
    preset_calls = []

    def preset_operations(self, *args, **kwargs):
        preset_calls.append(True)
        return ['logit', 'rf']

    monkeypatch.setattr(OperationsPreset, 'filter_operations_by_preset', preset_operations)
    if operations == []:
        with pytest.raises(ValueError, match='available_operations is empty'):
            params.init_composer_requirements(datetime.timedelta(minutes=1), OperationsExecutionScope())
        assert params.composer_requirements is None
    else:
        params.init_composer_requirements(datetime.timedelta(minutes=1), OperationsExecutionScope())
        assert params['available_operations'] == (operations if operations is not None else ['logit', 'rf'])
    assert bool(preset_calls) is (operations is None)
