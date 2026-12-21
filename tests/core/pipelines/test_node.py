import inspect
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from fedot.core.data.input_data.data import InputData
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.pipelines.node import PipelineNode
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


def _prepared_classification_data():
    return InputData.from_numpy(
        features_array=np.arange(30, dtype=float).reshape(15, 2),
        target_array=np.tile(np.arange(3), 5),
    )


def test_prepared_input_uses_normal_node_state_timing_and_parameter_updates(monkeypatch):
    parent = PipelineNode('logit')
    node = PipelineNode('knn', nodes_from=[parent])
    node.parameters = {'n_neighbors': 1000}
    node.log = Mock()
    resolve_input = Mock(side_effect=AssertionError('Prepared input must not resolve parents'))
    monkeypatch.setattr(node, '_get_tensor_data', resolve_input)

    @contextmanager
    def timer():
        yield SimpleNamespace(seconds_from_start=1.2345)

    monkeypatch.setattr('fedot.core.pipelines.node.Timer', timer)
    data = _prepared_classification_data()

    trained_output = node.fit(data, input_is_prepared=True)
    prediction = node.predict(data, output_mode='labels', input_is_prepared=True)

    assert node.fitted_operation is not None
    assert node.parameters['n_neighbors'] == round(len(data.idx) / 2)
    assert node.fit_time_in_seconds == 1.234
    assert node.inference_time_in_seconds == 1.234
    assert node.log.debug.call_count == 2
    assert trained_output.predict.shape == (15, 3)
    assert prediction.predict.shape == (15,)
    assert parent.fitted_operation is None
    assert parent.operation.fitted_operation is None
    resolve_input.assert_not_called()


def test_existing_node_calls_still_resolve_input_and_reuse_fitted_state(monkeypatch):
    node = PipelineNode('logit', nodes_from=[PipelineNode('logit')])
    data = _prepared_classification_data()
    resolve_input = Mock(return_value=data)
    monkeypatch.setattr(node, '_get_tensor_data', resolve_input)
    fit = Mock(wraps=node.operation.fit)
    monkeypatch.setattr(node.operation, 'fit', fit)

    node.fit(data)
    fitted_operation = node.fitted_operation
    node.fit(data)
    prediction = node.predict(data, output_mode='labels')

    fit.assert_called_once()
    assert node.fitted_operation is fitted_operation
    assert prediction.predict.shape == (15,)
    assert resolve_input.call_args_list == [
        call(tensor_data=data, parent_operation='fit'),
        call(tensor_data=data, parent_operation='fit'),
        call(tensor_data=data, parent_operation='predict'),
    ]


@pytest.mark.parametrize('method', ['fit', 'predict'])
def test_prepared_input_option_is_keyword_only(method):
    parameter = inspect.signature(getattr(PipelineNode, method)).parameters['input_is_prepared']

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is False
