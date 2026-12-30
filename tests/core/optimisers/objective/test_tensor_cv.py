import gc
import weakref

import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.model import Model
from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluateWithTensorData
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter
from fedot.core.optimisers.objective.evaluation_contracts import EvaluationComplete, EvaluationReused
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.objective.oof_objective_eval import PipelineOOFObjectiveEvaluate
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum, RegressionMetricsEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams


def data():
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(30, 3, generator=generator)
    return TensorData(Task(TaskTypesEnum.classification), 'tabular', features,
                      target=torch.arange(30) % 2, idx=torch.arange(30) * 7 + 100)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))])
def test_cv_materializes_only_the_current_fold_and_reuses_completed_fitness(monkeypatch, device):
    source = data().to(device)
    selected = []
    fitted = []
    original_subset, original_fit = TensorData.subset_rows, Model.fit

    def subset(self, rows):
        result = original_subset(self, rows)
        selected.append(weakref.ref(result))
        return result

    def fit(self, **kwargs):
        assert isinstance(kwargs['data'], TensorData)
        fitted.append(kwargs['data'].idx.clone())
        return original_fit(self, **kwargs)

    monkeypatch.setattr(TensorData, 'subset_rows', subset)
    monkeypatch.setattr(Model, 'fit', fit)
    producer = DataSourceSplitter(cv_folds=3, shuffle=True).build(source)
    evaluator = PipelineObjectiveEvaluateWithTensorData(
        MetricsObjective(ClassificationMetricsEnum.accuracy), producer, expected_folds=3)

    def make_pipeline():
        node = PipelineNode('torch_linear')
        node.parameters = {'epochs': 2, 'validation_fraction': 0, 'random_state': 23}
        return Pipeline(node)

    pipeline = make_pipeline()
    assert len(evaluator._evaluation_strategy.cases(evaluator, pipeline.descriptive_id)) == 3
    assert evaluator.tensor_data is source
    assert not selected

    result = evaluator.evaluate_result(pipeline)

    assert isinstance(result, EvaluationComplete)
    assert result.expected_folds == 3
    assert len(fitted) == 3
    assert len(selected) == 6
    assert not pipeline.is_fitted
    gc.collect()
    assert all(reference() is None for reference in selected)
    reused = evaluator.evaluate_result(make_pipeline())
    assert isinstance(reused, EvaluationReused)
    assert len(selected) == 6


def test_split_producer_preserves_original_row_labels_and_target():
    source = data()
    producer = DataSourceSplitter(cv_folds=3, shuffle=True).build(source)
    held_out = []
    for train, validation in producer():
        assert not torch.isin(train.idx, validation.idx).any()
        positions = (validation.idx - 100) // 7
        torch.testing.assert_close(validation.features, source.features[positions])
        torch.testing.assert_close(validation.target, source.target[positions])
        held_out.append(validation.idx)
    torch.testing.assert_close(torch.cat(held_out).sort().values, source.idx)
    repeated = DataSourceSplitter(cv_folds=3, shuffle=True).build(source)
    changed = DataSourceSplitter(cv_folds=3, shuffle=True, random_seed=43).build(source)
    assert producer.evaluation_data_version == repeated.evaluation_data_version
    assert producer.evaluation_data_version != changed.evaluation_data_version


def test_tuning_uses_the_same_cv_producer(monkeypatch):
    builder = TunerBuilder(Task(TaskTypesEnum.classification)).with_cv_folds(3)
    monkeypatch.setattr(builder, '_build_tuner', lambda producer, blocks, data: producer)
    producer = builder.build(data())
    assert len(tuple(producer())) == 3


@pytest.mark.parametrize('folds', [True, 1, 31])
def test_invalid_cv_does_not_silently_run_holdout(folds):
    with pytest.raises(ValueError, match='cv_folds'):
        DataSourceSplitter(cv_folds=folds).build(data())


def test_time_series_keeps_existing_holdout_until_temporal_cv_is_migrated():
    source = data()
    source.task = Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(forecast_length=2))
    producer = DataSourceSplitter(cv_folds=3).build(source)

    splits = tuple(producer())
    assert len(splits) == 1
    assert len(splits[0][0].features) + len(splits[0][1].features) == len(source.features)


@pytest.mark.parametrize('idx', [torch.arange(60), torch.randperm(60, generator=torch.Generator().manual_seed(3))],
                         ids=['sorted', 'shuffled'])
def test_multi_parent_pipeline_scores_rows_in_reference_order(idx):
    features = torch.randn(60, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    target = features @ torch.tensor([1., 2., 3.], dtype=torch.float64)
    source = TensorData(Task(TaskTypesEnum.regression), 'tabular', features, target=target, idx=idx)

    def build():
        scaling = PipelineNode('scaling')
        return Pipeline(PipelineNode('ridge', nodes_from=[PipelineNode('ridge', nodes_from=[scaling]),
                                                          PipelineNode('linear', nodes_from=[scaling])]))

    pipeline = build()
    pipeline.fit(source)
    output = pipeline.predict(source)
    assert torch.equal(output.idx, idx)
    assert torch.sqrt(torch.mean((output.predict.reshape(-1) - target) ** 2)) < 0.1
    objective = MetricsObjective(RegressionMetricsEnum.RMSE)
    folds = DataSourceSplitter(cv_folds=3, shuffle=True).build(source)
    assert PipelineObjectiveEvaluateWithTensorData(objective, folds).evaluate(build()).values[0] < 0.1
    oof = PipelineOOFObjectiveEvaluate(objective, source, cv_folds=3)
    assert oof.evaluate(build()).values[0] < 0.1
