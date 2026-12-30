"""Shared scoring and lifecycle guarantees across ordinary folds and cross-fitting."""
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from golem.core.optimisers.objective import Objective

from fedot.core.composer.metrics import Accuracy, ROCAUC, StructuralComplexity
from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.model import Model
from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluateWithTensorData
from fedot.core.optimisers.objective.evaluation_contracts import (
    EvaluationComplete, EvaluationIncomplete, EvaluationReused, FailureKind, RetryPolicy,
    RetryableEvaluationError, ValidationResult,
)
from fedot.core.optimisers.objective.evaluation_strategies import OOFPredictionSource
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.objective.oof_objective_eval import PipelineOOFObjectiveEvaluate
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.metrics_repository import ComplexityMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


@pytest.fixture
def data():
    generator = torch.Generator().manual_seed(42)
    features = torch.randn(30, 3, generator=generator)
    target = torch.arange(30) % 2
    features[:, 0] += target
    return TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.table, features,
                      target=target, idx=np.arange(30) + 100)


class OrdinaryPipeline:
    """Ordinary fit boundary; scoring reads deterministic validation predictions."""
    descriptive_id = 'ordinary-model'
    nodes = ('node',)
    depth = 1
    length = 1

    def __init__(self):
        self.is_fitted = False
        self.calls = self.cleanups = 0

    def fit(self, data, **kwargs):
        self.is_fitted = True
        self.calls += 1

    def predict(self, data, output_mode='default', **kwargs):
        assert self.is_fitted
        prediction = (data.target if output_mode == 'labels'
                      else torch.where(data.target == 1, 0.8, 0.2))
        return replace(data, predict=prediction)

    def unfit(self):
        self.cleanups += 1
        self.is_fitted = False


def evaluation(mode, data, objective, **kwargs):
    if mode == 'oof':
        return (PipelineOOFObjectiveEvaluate(objective, data, cv_folds=3, **kwargs),
                Pipeline(PipelineNode('logit')))
    pairs = [(data, data)] * (1 if mode == 'holdout' else 3)
    return (PipelineObjectiveEvaluateWithTensorData(objective, lambda: pairs, **kwargs), OrdinaryPipeline())


@pytest.mark.parametrize('mode', ['holdout', 'cv', 'oof'])
@pytest.mark.parametrize('objective_class', [MetricsObjective, Objective])
def test_all_modes_use_metric_prediction_path_and_common_penalty(data, mode, objective_class, monkeypatch):
    if objective_class is MetricsObjective:
        objective = MetricsObjective([ROCAUC.get_value, ROCAUC.get_value_with_penalty,
                                      Accuracy.get_value, StructuralComplexity.get_value], is_multi_objective=True)
    else:
        objective = Objective({'auc': ROCAUC.get_value, 'penalized': ROCAUC.get_value_with_penalty,
                               'accuracy': Accuracy.get_value}, {'complexity': StructuralComplexity.get_value},
                              is_multi_objective=True)
    evaluator, graph = evaluation(mode, data, objective)
    sources = []
    original_prediction = ROCAUC._simple_prediction

    def read_prediction(cls, *args, **kwargs):
        sources.append(kwargs['prediction_source'])
        return original_prediction(*args, **kwargs)

    monkeypatch.setattr(ROCAUC, '_simple_prediction', classmethod(read_prediction))
    outcome = evaluator.evaluate_result(graph)

    assert isinstance(outcome, EvaluationComplete)
    assert outcome.expected_folds == (3 if mode == 'cv' else 1)
    auc, penalized, accuracy, complexity = outcome.metrics
    assert penalized == pytest.approx(auc + min(abs(complexity * auc * ROCAUC.max_penalty_part),
                                                abs(auc * ROCAUC.max_penalty_part)))
    assert -1 <= accuracy <= 0
    assert len(sources) == 2 * outcome.expected_folds
    assert all(isinstance(source, OOFPredictionSource) if mode == 'oof' else source is graph for source in sources)
    assert not graph.is_fitted


@pytest.mark.parametrize('mode', ['holdout', 'cv', 'oof'])
def test_metric_failure_is_retried_and_success_reused_by_common_lifecycle(data, mode, monkeypatch):
    calls = []
    original_metric = Accuracy.metric

    def transient_metric(reference, predicted):
        calls.append(1)
        if len(calls) == 1:
            raise RetryableEvaluationError('metric service temporarily unavailable')
        return original_metric(reference, predicted)

    monkeypatch.setattr(Accuracy, 'metric', staticmethod(transient_metric))
    evaluator, graph = evaluation(mode, data, MetricsObjective(Accuracy.get_value), retry_policy=RetryPolicy(2))
    outcome = evaluator.evaluate_result(graph)

    assert isinstance(outcome, EvaluationComplete)
    assert outcome.folds[0].attempts == 2
    assert outcome.attempts[0].failure.kind is FailureKind.TRANSIENT
    assert not graph.is_fitted
    calls_before_reuse = len(calls)
    reused = evaluator.evaluate_result(graph)
    assert isinstance(reused, EvaluationReused)
    assert reused.original is outcome
    assert len(calls) == calls_before_reuse
    evaluator.clear_results()
    assert evaluator.last_outcome is None
    assert isinstance(evaluator.evaluate_result(graph), EvaluationComplete)


@pytest.mark.parametrize('mode', ['holdout', 'cv', 'oof'])
@pytest.mark.parametrize('failure', [ValueError('bad metric'), RuntimeError('backend'), float('nan')])
def test_failed_metric_never_becomes_a_default_or_partial_success(data, mode, failure, monkeypatch):
    def fail(reference, predicted):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(Accuracy, 'metric', staticmethod(fail))
    evaluator, graph = evaluation(mode, data, MetricsObjective([ROCAUC.get_value, Accuracy.get_value]))
    outcome = evaluator.evaluate_result(graph)
    assert isinstance(outcome, EvaluationIncomplete)
    assert outcome.failure.kind is FailureKind.METRIC
    assert not outcome.folds
    assert not evaluator._completed
    assert not graph.is_fitted


def test_oof_fit_failure_and_cleanup_failure_use_common_classification(data, monkeypatch):
    evaluator, graph = evaluation('oof', data, MetricsObjective(Accuracy.get_value))
    monkeypatch.setattr(Model, 'fit', Mock(side_effect=ValueError('cannot fit')))
    outcome = evaluator.evaluate_result(graph)
    assert outcome.failure.kind is FailureKind.FIT
    monkeypatch.setattr(graph, 'unfit', Mock(side_effect=RuntimeError('cannot release')))
    outcome = evaluator.evaluate_result(graph)
    assert outcome.failure.kind is FailureKind.CLEANUP
    assert outcome.attempts[0].failure.kind is FailureKind.FIT
    assert not evaluator._completed


def test_oof_validation_happens_before_execution(data, monkeypatch):
    evaluator, graph = evaluation('oof', data, MetricsObjective(Accuracy.get_value),
                                  validator=lambda _: ValidationResult(('rejected',)))
    fit = Mock(side_effect=AssertionError('must not fit'))
    monkeypatch.setattr(Model, 'fit', fit)
    outcome = evaluator.evaluate_result(graph)
    assert outcome.failure.kind is FailureKind.VALIDATION
    fit.assert_not_called()


def test_public_metric_fallback_is_preserved_outside_strict_evaluation(data, monkeypatch):
    graph = OrdinaryPipeline()
    graph.log = Mock()
    graph.fit(data)
    monkeypatch.setattr(Accuracy, 'metric', Mock(side_effect=ValueError('bad metric')))
    assert Accuracy.get_value(graph, data) == Accuracy.default_value
    with pytest.raises(ValueError, match='bad metric'):
        Accuracy.get_value(graph, data, prediction_source=graph)
    with pytest.raises(ValueError, match='bad metric'):
        MetricsObjective(Accuracy.get_value).evaluate_strict(graph, reference_data=data)


@pytest.mark.parametrize('evaluation_limit, expected_budget', [(None, 30), (20, 20), (60, 30)])
def test_oof_budget_is_capped_by_the_candidate_evaluation_limit(data, monkeypatch, evaluation_limit, expected_budget):
    """OOF is one case: its K-fit budget is also bounded by the whole-candidate limit."""
    evaluation_time = None if evaluation_limit is None else timedelta(seconds=evaluation_limit)
    evaluator, _ = evaluation('oof', data, MetricsObjective([Accuracy.get_value]),
                              time_constraint=timedelta(seconds=10), evaluation_time_constraint=evaluation_time)
    graph = Pipeline(PipelineNode('logit', nodes_from=[PipelineNode('logit')]))
    budgets = []
    original_cross_fit = Pipeline.cross_fit

    def cross_fit(self, tensor_data, cv_folds, **kwargs):
        budgets.append(kwargs['time_constraint'])
        return original_cross_fit(self, tensor_data, cv_folds, **kwargs)

    monkeypatch.setattr(Pipeline, 'cross_fit', cross_fit)
    assert isinstance(evaluator.evaluate_result(graph), EvaluationComplete)
    assert len(budgets) == 1
    assert timedelta(seconds=expected_budget - 1) < budgets[0] <= timedelta(seconds=expected_budget)


def test_oof_source_serves_prepared_modes_without_inference_or_training(data):
    predicted = replace(deepcopy(data), predict=torch.zeros(len(data.features)))
    source = OOFPredictionSource({'labels': predicted})
    assert source.predict(data, 'labels') is predicted
    with pytest.raises(KeyError):
        source.predict(data, 'full_probs')


def test_oof_evaluation_enters_pipeline_cross_fit_and_exposes_training_time(data, monkeypatch):
    objective = MetricsObjective([Accuracy.get_value, ComplexityMetricsEnum.computation_time], is_multi_objective=True)
    evaluator, graph = evaluation('oof', data, objective)
    calls = []
    original_cross_fit = Pipeline.cross_fit

    def cross_fit(self, tensor_data, cv_folds, **kwargs):
        calls.append((self, tensor_data, cv_folds))
        return original_cross_fit(self, tensor_data, cv_folds, **kwargs)

    monkeypatch.setattr(Pipeline, 'cross_fit', cross_fit)
    outcome = evaluator.evaluate_result(graph)

    assert isinstance(outcome, EvaluationComplete)
    assert calls == [(graph, data, 3)]
    assert np.isfinite(outcome.metrics[1]) and outcome.metrics[1] >= 0
    assert not graph.is_fitted
