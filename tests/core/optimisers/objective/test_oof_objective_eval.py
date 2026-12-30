import logging

import pytest
from sklearn.datasets import load_iris

from fedot import Fedot, create_data
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.objective.oof_objective_eval import PipelineOOFObjectiveEvaluate
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof import PipelineOOFExecutor
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum


def _iris_tensor_data():
    dataset = load_iris()
    return create_data(dataset.data, target=dataset.target, use_cache=False)


@pytest.mark.unit
@pytest.mark.parametrize('parents', [('scaling',), ('logit', 'scaling')])
def test_oof_objective_scores_all_metrics_in_a_single_fit_per_fold(parents, monkeypatch):
    data = _iris_tensor_data()
    pipeline = Pipeline(PipelineNode('logit', nodes_from=[PipelineNode(name) for name in parents]))
    calls = []
    original = PipelineNode.fit

    def track_fit(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PipelineNode, 'fit', track_fit)
    objective_eval = PipelineOOFObjectiveEvaluate(
        objective=MetricsObjective(
            [ClassificationMetricsEnum.ROCAUC, ClassificationMetricsEnum.accuracy],
            is_multi_objective=True,
        ),
        tensor_data=data,
        cv_folds=3,
    )

    fitness = objective_eval.evaluate(pipeline)

    assert fitness.valid
    assert len(fitness.values) == 2
    assert len(calls) == 3 * len(pipeline.nodes)
    assert not pipeline.is_fitted


@pytest.mark.unit
def test_each_oof_prediction_uses_a_model_without_its_rows(monkeypatch):
    data = _iris_tensor_data()
    pipeline = Pipeline(PipelineNode('logit', nodes_from=[PipelineNode('scaling')]))
    fitted_rows = {}

    for node in pipeline.nodes:
        original_fit = node.operation.fit
        original_predict = node.operation.predict

        def record_fit(*args, _node=node, _fit=original_fit, **kwargs):
            fitted_rows[(_node.descriptive_id, kwargs['fold_id'])] = set(kwargs['data'].idx.tolist())
            return _fit(*args, **kwargs)

        def assert_predict_is_oof(*args, _node=node, _predict=original_predict, **kwargs):
            train_rows = fitted_rows[(_node.descriptive_id, kwargs['fold_id'])]
            assert train_rows.isdisjoint(set(kwargs['data'].idx.tolist()))
            return _predict(*args, **kwargs)

        monkeypatch.setattr(node.operation, 'fit', record_fit)
        monkeypatch.setattr(node.operation, 'predict', assert_predict_is_oof)

    output = PipelineOOFExecutor(pipeline, data, cv_folds=3).predict_oof(output_mode='labels')

    assert len(output.predict) == len(data.target)
    assert len(fitted_rows) == 3 * len(pipeline.nodes)


@pytest.mark.unit
@pytest.mark.parametrize('evaluation_mode', [PipelineEvaluationMode.default, PipelineEvaluationMode.oof])
def test_evaluation_modes_available_from_api(evaluation_mode):
    data = _iris_tensor_data()
    initial_assumption = Pipeline(PipelineNode('logit'))
    model = Fedot(
        problem='classification',
        timeout=0.1,
        preset='fast_train',
        max_depth=2,
        max_arity=2,
        pop_size=2,
        num_of_generations=1,
        cv_folds=3,
        evaluation_mode=evaluation_mode.value,
        available_operations=['logit'],
        initial_assumption=initial_assumption,
        with_tuning=False,
        show_progress=False,
        logging_level=logging.CRITICAL,
    )

    train_data = model.create_data(data.features, target=data.target)
    pipeline = model.fit(train_data)

    assert isinstance(pipeline, Pipeline)
    assert model.params.composer_requirements.evaluation_mode is evaluation_mode
