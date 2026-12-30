from inspect import signature
from itertools import chain

import pytest

from fedot import Fedot, FedotBuilder
from fedot.api.builder import DEFAULT_VALUE
from fedot.api.api_utils.api_params_repository import ApiParamsRepository
from fedot.api.api_utils.api_params_rules import OperationsExecutionScope
from fedot.api.api_utils.params import ApiParams
from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode
from fedot.core.repository.tasks import TaskTypesEnum


@pytest.fixture(name='fedot_builder_methods', scope='session')
def get_fedot_builder_methods():
    return {func_name: func for func_name in dir(FedotBuilder) if
            callable(func := getattr(FedotBuilder, func_name)) and
            not func_name.startswith('_')
            }


def test_setters_chain_returns_the_builder(fedot_builder_methods):
    builder = FedotBuilder('classification')
    for method_name in fedot_builder_methods.keys():
        if method_name in ['build']:
            continue
        method = getattr(builder, method_name)
        builder = method()

    assert isinstance(builder, FedotBuilder)


@pytest.mark.parametrize('task_type', TaskTypesEnum)
def test_fedot_api_creation_preserves_default_params(task_type):
    if task_type is TaskTypesEnum.clustering:
        return
    task_type = task_type.name
    builder = FedotBuilder(task_type)
    fedot = builder.build()
    fedot_params = fedot.params
    default_params = ApiParams(input_params={}, problem=task_type)

    assert isinstance(fedot, Fedot)
    assert fedot_params == default_params


def test_names_and_return_annotations_of_param_setters(fedot_builder_methods):
    methods = fedot_builder_methods
    setters_by_annotation = {func_name for func_name, func in methods.items()
                             if signature(func).return_annotation == FedotBuilder.__name__}
    setters_by_name = {
        func_name for func_name in methods.keys() if func_name.startswith('setup_')}
    assert setters_by_annotation == setters_by_name


def test_no_unexpected_method_names(fedot_builder_methods):
    methods = fedot_builder_methods
    unexpected_method_names = {func_name for func_name in methods.keys() if not (
        func_name.startswith('setup_') or
        func_name in ['build'])}
    assert not unexpected_method_names


def test_param_setters_has_all_api_parameters(fedot_builder_methods):
    methods = fedot_builder_methods
    setter_signs = [sign for func in methods.values()
                    if (sign := signature(func)).return_annotation == FedotBuilder.__name__]
    builder_params = set(chain(*[sign.parameters.keys()
                         for sign in setter_signs]))
    builder_params.update(signature(FedotBuilder.__init__).parameters.keys())

    fedot_api_all_params = set(ApiParamsRepository.default_params_for_task(
        TaskTypesEnum.classification).keys())
    fedot_api_all_params.update(signature(Fedot.__init__).parameters.keys())
    fedot_api_all_params.discard('composer_tuner_params')

    assert builder_params == fedot_api_all_params


def test_builder_preserves_previous_values_when_new_setup_uses_default_sentinel():
    builder = FedotBuilder('classification')

    builder.setup_composition(timeout=3, preset='fast_train')
    builder.setup_composition(timeout=DEFAULT_VALUE)

    assert builder.api_params['timeout'] == 3
    assert builder.api_params['preset'] == 'fast_train'


@pytest.mark.parametrize('mode', ['oof', PipelineEvaluationMode.oof, 'default'])
def test_builder_passes_evaluation_mode_to_composer_requirements(mode):
    builder = FedotBuilder('classification').setup_pipeline_structure(available_operations=['logit'])
    builder.setup_pipeline_evaluation(evaluation_mode=mode)
    # Updating another setting must not reset an explicitly selected mode.
    builder.setup_pipeline_evaluation(cv_folds=3)

    model = builder.build()
    requirements = model.params.init_composer_requirements(datetime_composing=None,
                                                           scope=OperationsExecutionScope())

    assert requirements.evaluation_mode is PipelineEvaluationMode(mode)
    assert requirements.cv_folds == 3


def test_builder_forwards_tensor_data_settings():
    model = FedotBuilder('classification').setup_data_preprocessing(
        use_cache=False, tensor_data_config={'categorical_idx': [1]}).build()

    assert model.use_cache is False
    assert model.params.tensor_data_config['categorical_idx'] == [1]


def test_pipeline_evaluation_preserves_positional_arguments_and_default_mode():
    builder = FedotBuilder('classification')
    builder.setup_pipeline_evaluation('f1', 3, 2, True)

    assert builder.api_params == dict(problem='classification', metric='f1', cv_folds=3,
                                      max_pipeline_fit_time=2, collect_intermediate_metric=True)
    assert builder.build().params.get('evaluation_mode') == 'default'
