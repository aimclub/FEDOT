from contextvars import ContextVar
from datetime import timedelta
from unittest.mock import Mock

import func_timeout
import pytest

from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline


def test_untimed_execution_keeps_in_place_fit_behavior(monkeypatch):
    pipeline = Pipeline(PipelineNode('logit'))
    fitted = object()

    def execute(graph, cache):
        assert graph is pipeline
        graph.root_node.fitted_operation = fitted
        return 'output'

    timeout = Mock(side_effect=AssertionError('Untimed fit must not launch a worker'))
    monkeypatch.setattr(func_timeout, 'func_timeout', timeout)

    result = pipeline._run_execution(execute)

    assert result.output == 'output'
    assert result.fitted_operations == (fitted,)
    assert pipeline.root_node.fitted_operation is fitted
    timeout.assert_not_called()


def test_timed_execution_owns_state_and_propagates_context():
    pipeline = Pipeline(PipelineNode('logit'))
    context = ContextVar('execution_test_context', default=None)
    token = context.set('caller')
    workers = []

    def execute(graph, cache):
        assert context.get() == 'caller'
        assert graph is not pipeline
        graph.root_node.fitted_operation = 'trained'
        graph.root_node.parameters = {'C': 2.0}
        workers.append(graph)
        return 'output'

    try:
        result = pipeline._run_execution(execute, timedelta(seconds=5))
    finally:
        context.reset(token)

    assert result.output == 'output'
    assert result.fitted_operations == ('trained',)
    assert result.parameters[0]['C'] == 2.0
    assert not workers[0].is_fitted
    assert not pipeline.is_fitted
    assert pipeline.root_node.parameters.get('C') != 2.0


def test_late_success_is_rejected_before_cache_publication(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr('fedot.core.pipelines.pipeline.monotonic', lambda: clock[0])
    pipeline = Pipeline(PipelineNode('logit'))
    backend = Mock()
    workers = []

    def execute(graph, cache):
        graph.root_node.fitted_operation = 'late-model'
        cache.save_node_prediction('node', 'default', 0, 'prediction')
        workers.append(graph)
        clock[0] = 6.0
        return 'late-output'

    # Simulate a native fit returning late before the wrapper interrupts it.
    monkeypatch.setattr(func_timeout, 'func_timeout', lambda seconds, function, args: function(*args))

    with pytest.raises(TimeoutError, match='time constraint'):
        pipeline._run_execution(execute, timedelta(seconds=5), backend)

    assert not pipeline.is_fitted
    assert not workers[0].is_fitted
    assert pipeline.computation_time is None
    backend.save_node_prediction.assert_not_called()


@pytest.mark.parametrize('seconds', [0, -1])
def test_invalid_time_limit_is_rejected_before_execution(seconds):
    execute = Mock()

    with pytest.raises(ValueError, match='positive'):
        Pipeline(PipelineNode('logit'))._run_execution(execute, timedelta(seconds=seconds))

    execute.assert_not_called()
