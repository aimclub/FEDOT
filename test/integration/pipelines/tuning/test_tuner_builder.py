from test.unit.validation.test_table_cv import get_classification_data
from test.unit.optimizer.test_pipeline_objective_eval import pipeline_first_test
from test.integration.pipelines.tuning.test_pipeline_tuning import get_not_default_search_space
from fedot.core.repository.metrics_repository import ClassificationMetricsEnum, MetricIDType
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.optimisers.objective.data_source_splitter import DataSourceSplitter
from fedot.core.optimisers.objective import PipelineObjectiveEvaluateWithTensorData
from fedot.core.data.input_data.data import InputData
from fedot.core.constants import DEFAULT_TUNING_ITERATIONS_NUMBER
from hyperopt import tpe
from golem.core.tuning.simultaneous import SimultaneousTuner
from datetime import timedelta
from typing import Optional

import numpy as np
import pytest
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from golem.core.tuning.hyperopt_tuner import HyperoptTuner
from golem.core.tuning.iopt_tuner import IOptTuner
from golem.core.tuning.sequential import SequentialTuner

pytest.skip('Legacy InputData tuner builder tests are not supported in TensorData-only path',
            allow_module_level=True)
# TODO: refactor this tests for tensor data after refactor of tuner builder.


def get_objective_evaluate(metric: MetricIDType, data: InputData,
                           cv_folds: Optional[int] = None) \
        -> PipelineObjectiveEvaluateWithTensorData:
    objective = MetricsObjective(metric)
    data_producer = DataSourceSplitter(cv_folds).build(data)
    objective_evaluate = PipelineObjectiveEvaluateWithTensorData(objective, data_producer)
    return objective_evaluate


def test_tuner_builder_with_default_params():
    data = get_classification_data()
    pipeline = pipeline_first_test()
    tuner = TunerBuilder(data.task).build(data)
    objective_evaluate = get_objective_evaluate(
        ClassificationMetricsEnum.ROCAUC_penalty, data)
    assert isinstance(tuner, HyperoptTuner)
    assert np.isclose(tuner.objective_evaluate(pipeline).value,
                      objective_evaluate.evaluate(pipeline).value)
    assert isinstance(tuner.search_space, PipelineSearchSpace)
    assert tuner.iterations == DEFAULT_TUNING_ITERATIONS_NUMBER
    assert tuner.algo == tpe.suggest


@pytest.mark.parametrize('tuner_class', [SimultaneousTuner, SequentialTuner, IOptTuner])
def test_tuner_builder_with_custom_params(tuner_class):
    data = get_classification_data()
    pipeline = pipeline_first_test()
    metric = ClassificationMetricsEnum.accuracy
    cv_folds = 3

    objective_evaluate = get_objective_evaluate(metric, data, cv_folds)
    timeout = timedelta(minutes=2)
    early_stopping = 100
    iterations = 10
    search_space = get_not_default_search_space()

    tuner = (
        TunerBuilder(data.task)
        .with_tuner(tuner_class)
        .with_metric(metric)
        .with_cv_folds(cv_folds)
        .with_timeout(timeout)
        .with_early_stopping_rounds(early_stopping)
        .with_iterations(iterations)
        .with_search_space(search_space)
        .build(data)
    )

    assert isinstance(tuner, tuner_class)
    assert np.isclose(tuner.objective_evaluate(pipeline).value,
                      objective_evaluate.evaluate(pipeline).value)
    assert tuner.search_space == search_space
    assert tuner.iterations == iterations
    assert tuner.timeout.seconds == int(timeout.seconds)


class DummyTuner:
    def __init__(self, *args, history=None, **kwargs):
        self.history = history


def test_tuner_builder_passes_history_to_tuner():
    data = get_classification_data()
    history = object()

    tuner = (
        TunerBuilder(data.task)
        .with_tuner(DummyTuner)
        .with_history(history)
        .build(data)
    )

    assert tuner.history is history
