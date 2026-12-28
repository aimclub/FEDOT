import pytest
import torch

from fedot.api.api_utils.presets import OperationsPreset
from fedot.core.operations import operation_execution as execution
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
from fedot.core.repository.operation_types_repository import get_all_operations_for_task, get_operations_for_task
from fedot.core.repository.tasks import Task, TaskTypesEnum

POOLED = {
    TaskTypesEnum.classification: ['torch_mlp', 'hist_gb', 'extra_trees', 'tab_resnet'],
    TaskTypesEnum.regression: ['torch_linear_reg', 'torch_mlp_reg', 'hist_gbreg', 'tab_resnetreg'],
}
# FT-Transformer, TabM, RealMLP and EBM fit too long for the generation-wide search without dataset-size based
# selection; mlpreg is deprecated.
EXPLICIT_ONLY = {
    TaskTypesEnum.classification: ['ft_transformer', 'tabm', 'realmlp', 'ebm'],
    TaskTypesEnum.regression: ['ft_transformerreg', 'tabmreg', 'realmlpreg', 'ebmreg', 'mlpreg'],
}
FAST_TRAIN = {'torch_linear', 'torch_linear_reg', 'torch_mlp', 'torch_mlp_reg', 'hist_gb', 'hist_gbreg', 'extra_trees'}
NOT_STABLE = {'tabm', 'tabmreg', 'realmlp', 'realmlpreg', 'tab_resnet', 'tab_resnetreg'}
EXTRA_DEPENDENCIES = {'tabm', 'pytabkit', 'rtdl_revisiting_models', 'interpret'}
OPTIONAL_DEPENDENCY_MODELS = NOT_STABLE | {'ebm', 'ebmreg'}


def _preset_pool(task_type, preset_name, **kwargs):
    return set(OperationsPreset(Task(task_type), preset_name).filter_operations_by_preset(**kwargs))


@pytest.mark.parametrize('task_type', list(POOLED))
def test_new_models_are_in_default_pool_except_explicit_only(task_type):
    task = Task(task_type)
    default_pool = set(get_operations_for_task(task, mode='model'))

    assert set(POOLED[task_type]) <= default_pool
    assert set(EXPLICIT_ONLY[task_type]) <= set(get_all_operations_for_task(task, mode='model'))
    assert not set(EXPLICIT_ONLY[task_type]) & default_pool


@pytest.mark.parametrize('task_type', list(POOLED))
def test_presets_take_new_models_by_their_meaning(task_type):
    new_models = set(POOLED[task_type])
    best_quality = _preset_pool(task_type, 'best_quality')
    fast_train = _preset_pool(task_type, 'fast_train')
    stable = _preset_pool(task_type, 'stable')

    assert new_models <= best_quality
    assert new_models & fast_train == new_models & FAST_TRAIN
    assert new_models & stable == new_models - NOT_STABLE
    assert not set(EXPLICIT_ONLY[task_type]) & (best_quality | fast_train | stable)


@pytest.mark.parametrize('task_type', list(POOLED))
@pytest.mark.parametrize('preset_name', ['best_quality', 'auto'])
def test_models_with_missing_optional_dependencies_leave_the_pool(monkeypatch, task_type, preset_name):
    def pool(missing):
        monkeypatch.setattr(execution, 'is_dependency_importable', lambda dependency: dependency not in missing)
        return _preset_pool(task_type, preset_name, data_device=torch.device('cpu'))

    removed = pool(missing=set()) - pool(missing=EXTRA_DEPENDENCIES)

    assert removed == set(POOLED[task_type]) & OPTIONAL_DEPENDENCY_MODELS


@pytest.mark.parametrize('operation', [operation for operations in POOLED.values() for operation in operations
                                       if operation != 'torch_linear_reg'])
def test_pooled_models_have_search_spaces_without_epochs(operation):
    # torch_linear_reg is closed-form least squares and has nothing to tune, like 'linear'.
    space = PipelineSearchSpace().parameters_per_operation[operation]

    assert space
    assert not {'epochs', 'n_epochs'} & set(space)
