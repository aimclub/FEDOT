import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.optimisers.objective.data_source_context import build_internal_composer_tensor_data_source_context
from fedot.core.optimisers.objective.oof_objective_eval import PipelineOOFObjectiveEvaluate
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.tasks import Task, TaskTypesEnum


class _FakeTuner:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_tuner_builder_build_uses_regular_splitter_boundary(monkeypatch):
    # TODO: refactor this tests for tensor data after refactor of tuner builder.
    pytest.skip('Legacy regular InputData TunerBuilder.build is not supported in TensorData-only path')
    captured = {}

    class FakeSplitter:
        def __init__(self, cv_folds, validation_blocks=None):
            captured['splitter_init'] = (cv_folds, validation_blocks)
            self.validation_blocks = 7

        def build(self, data):
            captured['build_data'] = data
            return 'regular-producer'

    monkeypatch.setattr(
        'fedot.core.pipelines.tuning.tuner_builder.DataSourceSplitter', FakeSplitter)
    monkeypatch.setattr(
        'fedot.core.pipelines.tuning.tuner_builder.MetricsObjective',
        lambda metric, is_multi_objective=False: (
            'objective', metric, is_multi_objective),
    )

    def fake_objective_evaluate(objective, data_producer, time_constraint=None, eval_n_jobs=1, validation_blocks=None):
        captured['objective'] = objective
        captured['data_producer'] = data_producer
        captured['validation_blocks'] = validation_blocks
        return 'objective-evaluate'

    monkeypatch.setattr(
        'fedot.core.pipelines.tuning.tuner_builder.PipelineObjectiveEvaluateWithTensorData',
        fake_objective_evaluate,
    )

    builder = TunerBuilder(Task(TaskTypesEnum.classification))
    builder.tuner_class = _FakeTuner

    tuner = builder.build('input-data')

    assert captured['build_data'] == 'input-data'
    assert captured['data_producer'] == 'regular-producer'
    assert captured['validation_blocks'] == 7
    assert tuner.kwargs['objective_evaluate'] == 'objective-evaluate'


def _capture_requests(monkeypatch):
    requests = []
    monkeypatch.setattr('fedot.core.pipelines.tuning.tuner_builder.build_evaluator',
                        lambda request: requests.append(request) or 'objective-evaluate')
    return requests


def test_tuner_builder_build_uses_tensor_splitter_boundary(monkeypatch):
    requests = _capture_requests(monkeypatch)
    builder = TunerBuilder(Task(TaskTypesEnum.regression)).with_random_seed(3)
    builder.tuner_class = _FakeTuner

    tuner = builder.build(_tensor_data())

    request, = requests
    train, test = next(request.data_producer())
    assert len(train.features) + len(test.features) == 40
    assert request.validation_blocks is None
    assert request.evaluation_mode is PipelineEvaluationMode.default
    assert request.random_seed == 3
    assert tuner.kwargs['objective_evaluate'] == 'objective-evaluate'


def test_tuner_builder_passes_history_and_candidate_limit(monkeypatch):
    from datetime import timedelta

    requests = _capture_requests(monkeypatch)
    history = object()
    builder = (TunerBuilder(Task(TaskTypesEnum.regression))
               .with_history(history)
               .with_evaluation_time_constraint(timedelta(seconds=40)))
    builder.tuner_class = _FakeTuner

    tuner = builder.build(_tensor_data())

    assert tuner.kwargs['history'] is history
    assert requests[0].evaluation_time_constraint == timedelta(seconds=40)


def test_tuner_builder_uses_composer_oof_evaluation(monkeypatch):
    requests = _capture_requests(monkeypatch)
    requirements = PipelineComposerRequirements(cv_folds=3, evaluation_mode='oof', random_seed=5)
    builder = TunerBuilder(Task(TaskTypesEnum.regression)).with_requirements(requirements)
    builder.tuner_class = _FakeTuner
    data = _tensor_data()

    builder.build(data)

    request, = requests
    assert request.evaluation_mode is PipelineEvaluationMode.oof
    assert request.data_producer is None
    assert request.tensor_data is data and request.cv_folds == 3 and request.random_seed == 5


def test_tuner_oof_evaluator_scores_candidates_out_of_fold():
    builder = TunerBuilder(Task(TaskTypesEnum.regression)).with_cv_folds(3).with_evaluation_mode('oof')
    builder.tuner_class = _FakeTuner

    evaluator = builder.build(_tensor_data()).kwargs['objective_evaluate']

    assert isinstance(evaluator, PipelineOOFObjectiveEvaluate)
    assert evaluator.evaluate(Pipeline(PipelineNode('linear'))).valid


@pytest.mark.parametrize('cv_folds', [None, 3])
def test_tuner_and_composer_evaluate_on_the_same_split(monkeypatch, cv_folds):
    data = _tensor_data()
    builder = TunerBuilder(Task(TaskTypesEnum.regression)).with_cv_folds(cv_folds)
    monkeypatch.setattr(builder, '_build_tuner', lambda producer, blocks, data: producer)

    tuner_folds = list(builder.build(data)())
    composer_folds = list(build_internal_composer_tensor_data_source_context(data, cv_folds).data_producer())

    assert len(tuner_folds) == len(composer_folds) == (cv_folds or 1)
    for (tuner_train, tuner_test), (composer_train, composer_test) in zip(tuner_folds, composer_folds):
        assert torch.equal(tuner_train.idx, composer_train.idx)
        assert torch.equal(tuner_test.idx, composer_test.idx)
    # Rows sorted by target must not yield the tail block, i.e. an extrapolation task.
    validation = tuner_folds[-1][1].idx
    assert not torch.equal(validation.sort().values, torch.arange(40 - len(validation), 40))


def _tensor_data():
    features = torch.arange(40, dtype=torch.float32).reshape(-1, 1)
    return TensorData(Task(TaskTypesEnum.regression), 'tabular', features, target=features[:, 0] * 2,
                      idx=torch.arange(40))
