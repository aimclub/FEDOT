import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.pipelines.node import PipelineNode
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.core.utils import DEFAULT_PARAMS_STUB, NESTED_PARAMS_LABEL


class _FittedOperationWithParams:
    def __init__(self, params):
        self._params = params

    def get_params(self):
        return self._params


def test_pipeline_node_parameters_setter_normalizes_default_and_nested_params():
    default_node = PipelineNode(operation_type='ridge')
    nested_node = PipelineNode(operation_type='ridge')

    default_node.parameters = DEFAULT_PARAMS_STUB
    nested_node.parameters = {NESTED_PARAMS_LABEL: {'alpha': 1.0}}

    assert default_node.parameters == {}
    assert nested_node.parameters['alpha'] == 1.0


def test_pipeline_node_update_params_uses_typed_merge_rule():
    node = PipelineNode(operation_type='ridge')
    node.parameters = {'alpha': 1.0}
    fitted_params = OperationParameters(alpha=1.0)
    fitted_params.update(beta=2.0)
    node.fitted_operation = _FittedOperationWithParams(fitted_params)

    node.update_params()

    assert node.parameters['alpha'] == 1.0
    assert node.parameters['beta'] == 2.0


def test_prepared_input_skips_parent_fit_but_keeps_node_parameter_updates():
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.arange(30, dtype=torch.float32).reshape(15, 2),
                      target=torch.arange(15) % 3, idx=torch.arange(15))
    parent = PipelineNode('logit')
    node = PipelineNode('knn', nodes_from=[parent])
    node.parameters = {'n_neighbors': 1000}

    trained = node.fit(data, input_is_prepared=True)
    predicted = node.predict(data, output_mode='labels', input_is_prepared=True)

    assert parent.fitted_operation is None
    assert node.parameters['n_neighbors'] == round(len(data.idx) / 2)
    assert trained.predict.shape == (15, 3)
    assert predicted.predict.shape == (15,)


def test_node_resolves_parents_and_reuses_fitted_state():
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.randn(15, 2, generator=torch.Generator().manual_seed(7)),
                      target=torch.arange(15) % 3, idx=torch.arange(15))
    parent = PipelineNode('logit')
    node = PipelineNode('logit', nodes_from=[parent])
    node.fit(data)
    fitted_parent, fitted_node = parent.fitted_operation, node.fitted_operation
    assert fitted_parent is not None

    node.fit(data)
    assert parent.fitted_operation is fitted_parent
    assert node.fitted_operation is fitted_node
    assert node.predict(data, output_mode='labels').predict.shape == (15,)
