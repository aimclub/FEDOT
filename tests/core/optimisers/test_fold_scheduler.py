from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from golem.core.optimisers.objective.objective import to_fitness
from golem.core.optimisers.opt_history_objects.individual import GraphEvalResult, Individual

from fedot import create_data
from fedot.core.optimisers.evaluation_hooks import EvaluationRequest, build_evaluator, evaluation_session
from fedot.core.optimisers.fold_scheduler import aggregate_folds, cpu_may_take_gpu_fold, preferred_cuda_operations
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.population import ContractEvaluationDispatcher, UniqueEvaluationDispatcher
from fedot.core.pipelines.adapters import PipelineAdapter
from fedot.core.pipelines.node import PrimaryNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements


def test_fold_aggregation_keeps_all_objectives_and_requires_complete_evaluation():
    def result(values):
        return GraphEvalResult('id', to_fitness(values, multi_objective=True), None,
                               {'computation_time_in_seconds': 1.})

    results = [result((1., 4.)), result((5., 2.))]
    averaged = aggregate_folds(results)
    assert tuple(averaged.fitness.values) == (3., 3.)
    assert averaged.metadata['computation_time_in_seconds'] == 2.
    assert aggregate_folds([*results, None]) is None
    assert aggregate_folds([*results, result(None)]) is None


def test_device_preferences_only_include_beneficial_nodes_in_mixed_graph():
    operations = {'tabm', 'rf', 'scaling', 'logit'}
    assert preferred_cuda_operations(operations, 500) == {'tabm'}
    assert preferred_cuda_operations(operations, 20000) == {'tabm', 'rf'}


def test_idle_cpu_takes_gpu_fold_only_when_cpu_fit_is_not_expected_to_be_much_slower():
    rf, tabm = frozenset({'rf'}), frozenset({'tabm'})
    assert not cpu_may_take_gpu_fold(tabm, {}, 500)
    assert cpu_may_take_gpu_fold(rf, {}, 5000)
    assert not cpu_may_take_gpu_fold(rf, {}, 20000)
    assert cpu_may_take_gpu_fold(rf, {'cpu': 3., 'cuda': 2.}, 20000)
    assert not cpu_may_take_gpu_fold(rf, {'cpu': 65., 'cuda': 3.}, 5000)


@pytest.mark.integration
def test_parallel_cv_uses_each_original_fold_and_releases_workers():
    data = create_data(np.arange(60).reshape(30, 2), target=np.arange(30) % 2, use_cache=False)
    producer = DataSourceSplitter(cv_folds=3).build(data)

    def score(model, reference_data, **kwargs):
        assert model.is_fitted
        return float(reference_data.features[:, 0].mean())

    objective = MetricsObjective([score])
    evaluator = build_evaluator(EvaluationRequest(objective, producer))
    limited = build_evaluator(EvaluationRequest(objective, producer, evaluation_time_constraint=timedelta(seconds=30)))
    assert limited.parallel_folds is None
    pipeline = Pipeline(PrimaryNode('logit'))
    expected = evaluator.evaluate(pipeline)
    assert expected.valid
    adapter = PipelineAdapter()
    dispatcher = UniqueEvaluationDispatcher(ContractEvaluationDispatcher(adapter, n_jobs=2))
    optimizer = SimpleNamespace(eval_dispatcher=dispatcher)
    with evaluation_session(optimizer, evaluator, PipelineComposerRequirements(n_jobs=2)):
        assert dispatcher.delegate.fold_scheduler is not None
        result, = dispatcher.dispatch(evaluator.evaluate)([Individual(adapter.adapt(pipeline))])
        assert result.fitness.values == pytest.approx(expected.values)
    assert dispatcher.delegate.fold_scheduler is None
