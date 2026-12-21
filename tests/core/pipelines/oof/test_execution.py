from collections import Counter, defaultdict
from datetime import timedelta

import func_timeout
import numpy as np
import pytest
import torch

from fedot import create_data
from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.data_operation import DataOperation
from fedot.core.operations.model import Model
from fedot.core.optimisers.objective.evaluation_contracts import EvaluationIncomplete, FailureKind
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.objective.oof_objective_eval import PipelineOOFObjectiveEvaluate
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof import PipelineOOFExecutor, build_oof_splits
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


@pytest.fixture
def data():
    generator = np.random.default_rng(42)
    features = generator.normal(size=(60, 4))
    target = np.tile(np.arange(3), 20)
    features[:, 0] += target
    return TensorData(
        idx=generator.permutation(60) + 100,
        features=torch.as_tensor(features),
        target=torch.as_tensor(target),
        task=Task(
            TaskTypesEnum.classification),
        data_type=DataTypesEnum.table)


@pytest.mark.parametrize('depth', [1, 2, 3])
def test_each_model_is_fitted_five_times_without_refitting_ancestors(data, monkeypatch, depth):
    root = PipelineNode('logit')
    for _ in range(depth - 1):
        root = PipelineNode('logit', nodes_from=[root])
    pipeline = Pipeline(root)
    calls = Counter()
    original_fit = Model.fit

    def record_fit(self, **kwargs):
        calls[kwargs['descriptive_id']] += 1
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', record_fit)

    output = PipelineOOFExecutor(pipeline, data, cv_folds=5).predict_oof()

    assert sum(calls.values()) == 5 * depth
    assert list(calls.values()) == [5] * depth
    assert np.array_equal(output.idx, data.idx)
    assert np.array_equal(output.target, data.target)
    assert output.predict.shape == (60, 3)
    assert not pipeline.is_fitted
    assert all(node.operation.fitted_operation is None for node in pipeline.nodes)


def test_next_level_receives_only_completed_parent_oof_predictions(data, monkeypatch):
    first = PipelineNode('logit')
    root = PipelineNode('logit', nodes_from=[first])
    parent_predictions = {}
    parent_train_rows = {}
    observed_folds = defaultdict(list)
    original_fit, original_predict = Model.fit, Model.predict

    def record_fit(self, **kwargs):
        node_id = kwargs['descriptive_id']
        fold_data = kwargs['data']
        observed_folds[node_id].append(tuple(fold_data.idx))
        if node_id == first.descriptive_id:
            parent_train_rows[kwargs['fold_id']] = set(fold_data.idx)
        else:
            assert len(parent_predictions) == len(data.idx)
            expected = np.stack([parent_predictions[idx] for idx in fold_data.idx])
            assert np.allclose(fold_data.features, expected)
        return original_fit(self, **kwargs)

    def record_predict(self, **kwargs):
        output = original_predict(self, **kwargs)
        if kwargs['descriptive_id'] == first.descriptive_id:
            assert parent_train_rows[kwargs['fold_id']].isdisjoint(output.idx)
            parent_predictions.update(zip(output.idx, output.predict))
        return output

    monkeypatch.setattr(Model, 'fit', record_fit)
    monkeypatch.setattr(Model, 'predict', record_predict)
    pipeline = Pipeline(root)

    first_output = PipelineOOFExecutor(pipeline, data, cv_folds=5, random_seed=42).predict_oof()
    initial_folds = dict(observed_folds)
    observed_folds.clear()
    parent_predictions.clear()
    repeated = PipelineOOFExecutor(pipeline, data, cv_folds=5, random_seed=42).predict_oof()

    assert dict(observed_folds) == initial_folds
    assert np.allclose(first_output.predict, repeated.predict)
    for node, level in [(first, 1), (root, 2)]:
        expected = [tuple(data.idx[split.train_ids])
                    for split in build_oof_splits(data, cv_folds=5, random_seed=42 + level)]
        assert observed_folds[node.descriptive_id] == expected
    assert initial_folds[first.descriptive_id] != initial_folds[root.descriptive_id]


def test_shared_parent_model_is_not_fitted_again_for_another_branch(data, monkeypatch):
    first = PipelineNode('logit')
    second = PipelineNode('dt', nodes_from=[first])
    other_second = PipelineNode('logit', nodes_from=[first])
    root = PipelineNode('logit', nodes_from=[second, other_second])
    calls = Counter()
    original_fit = Model.fit

    def record_fit(self, **kwargs):
        calls[kwargs['descriptive_id']] += 1
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', record_fit)

    PipelineOOFExecutor(Pipeline(root), data, cv_folds=5).predict_oof()

    assert len(calls) == 4
    assert list(calls.values()) == [5] * 4


def test_scaling_between_models_uses_the_current_fold_without_refitting_parent(data, monkeypatch):
    first = PipelineNode('logit')
    scaling = PipelineNode('scaling', nodes_from=[first])
    root = PipelineNode('logit', nodes_from=[scaling])
    transformed_train = {}
    model_fits = []
    original_transform_fit, original_model_fit = DataOperation.fit, Model.fit

    def record_transform_fit(self, **kwargs):
        fitted, output = original_transform_fit(self, **kwargs)
        transformed_train[frozenset(kwargs['data'].idx)] = output.features
        return fitted, output

    def assert_model_input(self, **kwargs):
        model_fits.append(kwargs['descriptive_id'])
        if kwargs['descriptive_id'] == root.descriptive_id:
            expected = transformed_train[frozenset(kwargs['data'].idx)]
            assert np.allclose(kwargs['data'].features, expected)
        return original_model_fit(self, **kwargs)

    monkeypatch.setattr(DataOperation, 'fit', record_transform_fit)
    monkeypatch.setattr(Model, 'fit', assert_model_input)

    PipelineOOFExecutor(Pipeline(root), data, cv_folds=5).predict_oof()

    assert len(model_fits) == 10
    assert len(transformed_train) == 5


def test_multiple_metrics_share_fitted_fold_models(data, monkeypatch):
    root = PipelineNode('logit', nodes_from=[PipelineNode('logit')])
    fits = []
    original_fit = Model.fit

    def record_fit(self, **kwargs):
        fits.append(kwargs['descriptive_id'])
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', record_fit)
    tensor_data = create_data(data.features, target=data.target, use_cache=False)
    evaluator = PipelineOOFObjectiveEvaluate(
        MetricsObjective([ClassificationMetricsEnum.ROCAUC, ClassificationMetricsEnum.accuracy],
                         is_multi_objective=True), tensor_data, cv_folds=5)

    result = evaluator.evaluate(Pipeline(root))

    assert result.valid
    assert len(result.values) == 2
    assert len(fits) == 10


def test_knn_fold_corrections_use_node_update_without_mutating_candidate(data, monkeypatch):
    node = PipelineNode('knn')
    node.parameters = {'n_neighbors': 1000}
    original_parameters = node.parameters.copy()
    corrected_nodes = []
    original_update = PipelineNode.update_params

    def record_update(self):
        assert self is not node
        assert self.fitted_operation is not None
        original_update(self)
        corrected_nodes.append((self, self.parameters.copy()))

    monkeypatch.setattr(PipelineNode, 'update_params', record_update)

    output = PipelineOOFExecutor(Pipeline(node), data, cv_folds=5).predict_oof()

    assert output.predict.shape == (60, 3)
    assert len(corrected_nodes) == 5
    assert len({id(fold_node) for fold_node, _ in corrected_nodes}) == 5
    assert all(params['n_neighbors'] == 24 for _, params in corrected_nodes)
    assert all(fold_node.content is not node.content for fold_node, _ in corrected_nodes)
    assert node.parameters == original_parameters
    assert node.fitted_operation is None
    assert node.operation.fitted_operation is None


@pytest.mark.parametrize('expired_phase', ['fit', 'predict'])
def test_deadline_is_checked_after_the_last_fold(data, monkeypatch, expired_phase):
    clock = [0.0]
    monkeypatch.setattr('fedot.core.pipelines.pipeline.monotonic', lambda: clock[0])
    original_call = getattr(Model, expired_phase)
    calls = []

    def expire_on_last_call(self, **kwargs):
        result = original_call(self, **kwargs)
        calls.append(kwargs['fold_id'])
        if len(calls) == 5:
            clock[0] = 6.0
        return result

    monkeypatch.setattr(Model, expired_phase, expire_on_last_call)
    tensor_data = create_data(data.features, target=data.target, use_cache=False)
    evaluator = PipelineOOFObjectiveEvaluate(
        MetricsObjective(ClassificationMetricsEnum.accuracy), tensor_data, cv_folds=5,
        time_constraint=timedelta(seconds=1))

    outcome = evaluator.evaluate_result(Pipeline(PipelineNode('logit')))

    assert isinstance(outcome, EvaluationIncomplete)
    assert outcome.failure.kind is FailureKind.TIMEOUT
    assert len(calls) == 5


def test_regression_models_also_receive_oof_features(data, monkeypatch):
    data.task = Task(TaskTypesEnum.regression)
    data.target = data.features[:, 0] * 2 + data.features[:, 1]
    pipeline = Pipeline(PipelineNode('ridge', nodes_from=[PipelineNode('ridge')]))
    calls = []
    original_fit = Model.fit

    def record_fit(self, **kwargs):
        calls.append(kwargs['descriptive_id'])
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', record_fit)

    output = PipelineOOFExecutor(pipeline, data, cv_folds=5).predict_oof()

    assert len(calls) == 10
    assert len(output.predict) == len(data.target)
    assert np.isfinite(output.predict).all()


def test_evaluator_rejects_deadline_expiring_during_metric_calculation(data, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr('fedot.core.pipelines.pipeline.monotonic', lambda: clock[0])
    tensor_data = create_data(data.features, target=data.target, use_cache=False)
    evaluator = PipelineOOFObjectiveEvaluate(
        MetricsObjective(ClassificationMetricsEnum.accuracy), tensor_data, cv_folds=5,
        time_constraint=timedelta(seconds=1))

    def expired_metrics(*args):
        clock[0] = 6.0
        return (0.8,)

    monkeypatch.setattr(evaluator, '_score', expired_metrics)

    outcome = evaluator.evaluate_result(Pipeline(PipelineNode('logit')))

    assert isinstance(outcome, EvaluationIncomplete)
    assert outcome.failure.kind is FailureKind.TIMEOUT


def test_oof_uses_node_fit_and_predict_with_prepared_input_for_each_fold(data, monkeypatch):
    parent = PipelineNode('logit')
    root = PipelineNode('logit', nodes_from=[parent])
    pipeline = Pipeline(root)
    fitted_nodes, predicted_nodes = [], []
    original_fit, original_predict = PipelineNode.fit, PipelineNode.predict

    def record_fit(self, tensor_data, **kwargs):
        assert kwargs['input_is_prepared'] is True
        assert isinstance(tensor_data, TensorData)
        assert self.fitted_operation is None
        result = original_fit(self, tensor_data, **kwargs)
        assert self.fitted_operation is not None
        fitted_nodes.append(self)
        return result

    def record_predict(self, tensor_data, **kwargs):
        assert kwargs['input_is_prepared'] is True
        assert self.fitted_operation is not None
        predicted_nodes.append(self)
        return original_predict(self, tensor_data, **kwargs)

    monkeypatch.setattr(PipelineNode, 'fit', record_fit)
    monkeypatch.setattr(PipelineNode, 'predict', record_predict)

    outputs = PipelineOOFExecutor(pipeline, data, cv_folds=5).predict_oof_modes(('labels', 'full_probs'))

    assert len(fitted_nodes) == 10
    assert len(predicted_nodes) == 15
    assert len({id(node) for node in fitted_nodes}) == 10
    assert all(node is not root and node is not parent for node in fitted_nodes)
    assert outputs['labels'].predict.shape == (60,)
    assert outputs['full_probs'].predict.shape == (60, 3)
    assert np.array_equal(outputs['labels'].predict, np.argmax(outputs['full_probs'].predict, axis=1))
    assert all(node.fit_time_in_seconds == 0 for node in pipeline.nodes)
    assert all(node.inference_time_in_seconds == 0 for node in pipeline.nodes)
    assert not pipeline.is_fitted


def test_oof_requests_start_at_root_and_reuse_completed_parent_results(data, monkeypatch):
    parent = PipelineNode('logit')
    root = PipelineNode('logit', nodes_from=[parent])
    executor = PipelineOOFExecutor(Pipeline(root), data, cv_folds=5)
    requests = []
    original_predict = executor._predict_node_oof

    def record_request(node, *args, **kwargs):
        requests.append(node)
        return original_predict(node, *args, **kwargs)

    monkeypatch.setattr(executor, '_predict_node_oof', record_request)

    executor.predict_oof()

    assert requests[0] is root
    assert requests[1] is parent


def test_oof_budget_is_fold_count_times_fit_limit_and_not_per_level(data, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr('fedot.core.pipelines.pipeline.monotonic', lambda: clock[0])
    root = PipelineNode('logit', nodes_from=[PipelineNode('logit')])
    tensor_data = create_data(data.features, target=data.target, use_cache=False)
    evaluator = PipelineOOFObjectiveEvaluate(
        MetricsObjective(ClassificationMetricsEnum.accuracy), tensor_data, cv_folds=5,
        time_constraint=timedelta(seconds=1))
    budgets = []

    def run_with_budget(seconds, function, args):
        budgets.append(seconds)
        result = function(*args)
        clock[0] = 4.0
        return result

    monkeypatch.setattr('func_timeout.func_timeout', run_with_budget)

    outcome = evaluator.evaluate_result(Pipeline(root))

    assert not isinstance(outcome, EvaluationIncomplete)
    assert budgets == [5.0]


def test_oof_timeout_cannot_publish_late_metrics_or_modify_candidate(data, monkeypatch):
    pipeline = Pipeline(PipelineNode('logit'))
    tensor_data = create_data(data.features, target=data.target, use_cache=False)
    evaluator = PipelineOOFObjectiveEvaluate(
        MetricsObjective(ClassificationMetricsEnum.accuracy), tensor_data, cv_folds=5,
        time_constraint=timedelta(seconds=1))
    pending = []
    workers = []

    def timeout(seconds, function, args):
        pending.append(lambda: function(*args))
        raise func_timeout.FunctionTimedOut()

    def late_metrics(graph, *args):
        workers.append(graph)
        graph.root_node.fitted_operation = 'late-model'
        graph.computation_time = 99
        return (0.8,)

    monkeypatch.setattr(func_timeout, 'func_timeout', timeout)
    monkeypatch.setattr(evaluator, '_score', late_metrics)

    outcome = evaluator.evaluate_result(pipeline)
    pending[0]()

    assert isinstance(outcome, EvaluationIncomplete)
    assert outcome.failure.kind is FailureKind.TIMEOUT
    assert evaluator.last_outcome is outcome
    assert not evaluator._completed
    assert pipeline.computation_time is None
    assert not pipeline.is_fitted
    assert workers[0] is not pipeline
    assert not workers[0].is_fitted
