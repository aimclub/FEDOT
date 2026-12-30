import pytest
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_rules import OutputModeEnum
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams


def test_pipeline_postprocess_uses_typed_postprocess_plan():
    pipeline = Pipeline()
    result = TensorData(
        task=Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(forecast_length=2)),
        data_type=DataTypesEnum.ts,
        features=torch.zeros((2, 1)),
        target=torch.zeros((2, 1)),
        predict=torch.tensor([[1.0], [2.0]]),
    )

    postprocessed = pipeline._postprocess(result, output_mode=OutputModeEnum.AUTO)

    assert postprocessed.predict.tolist() == [1.0, 2.0]


@pytest.mark.parametrize('mode', ['labels', OutputModeEnum.AUTO])
def test_pipeline_fits_root_and_returns_labels_without_mutating_inputs(mode):
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.arange(20, dtype=torch.float32).reshape(10, 2),
                      target=torch.arange(10) % 2, idx=torch.arange(10))
    pipeline = Pipeline(PipelineNode('logit'))

    train_output = pipeline.fit(data)
    prediction = pipeline.predict(data, output_mode=mode)

    assert pipeline.is_fitted
    assert train_output.predict is not None
    assert prediction.predict.shape == (10,)
    assert set(prediction.predict.tolist()) <= {0, 1}
    assert data.predict is None


def test_replace_n_jobs_updates_parameters_used_by_fit():
    node = PipelineNode('rfr')
    node.parameters = {'n_jobs': -1, 'max_depth': 3}
    untouched = PipelineNode('ridge', nodes_from=[node])
    untouched_params = dict(untouched.parameters)

    Pipeline(untouched).replace_n_jobs_in_nodes(1)

    assert node.parameters['n_jobs'] == 1 and node.parameters['max_depth'] == 3
    assert node._parameters.get('n_jobs') == 1
    assert untouched.parameters == untouched_params
