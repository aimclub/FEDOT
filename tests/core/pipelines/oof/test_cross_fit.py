from copy import deepcopy
from datetime import timedelta

import numpy as np
import pytest
import torch

from fedot.core.data.input_data.data import InputData, OutputData
from fedot.core.data.multimodal.supplementary_data import SupplementaryData
from fedot.core.data.tensor_data import TensorData
from fedot.core.operations.model import Model
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof.execution import CrossFitResult
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.validation.errors import FedotValidationError


@pytest.mark.unit
def test_cross_fit_result_adapts_legacy_data_to_tensor_contract():
    task = Task(TaskTypesEnum.classification)
    reference = InputData(
        idx=np.array([0, 1]),
        features=np.array([[1.0], [2.0]]),
        target=np.array([0, 1]),
        task=task,
        data_type=DataTypesEnum.table,
        supplementary_data=SupplementaryData(),
    )
    predicted = OutputData(
        idx=np.array([0, 1]),
        features=np.array([[1.0], [2.0]]),
        predict=np.array([[0.8], [0.9]]),
        target=np.array([0, 1]),
        task=task,
        data_type=DataTypesEnum.table,
        supplementary_data=SupplementaryData(),
    )

    metric_data = CrossFitResult.from_legacy(reference, {'default': predicted})

    assert torch.equal(metric_data.reference.target, torch.tensor([0, 1]))
    assert torch.equal(metric_data.predictions['default'].predict, torch.tensor([[0.8], [0.9]], dtype=torch.float64))
    assert np.array_equal(metric_data.reference.idx, reference.idx)


@pytest.mark.parametrize('time_constraint', [None, timedelta(seconds=10)])
def test_pipeline_cross_fit_returns_aligned_modes_without_publishing_fold_models(time_constraint, monkeypatch):
    features = torch.randn(30, 3, generator=torch.Generator().manual_seed(42))
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.table, features,
                      idx=np.arange(30) + 100, target=torch.arange(30) % 2)
    before = deepcopy(data)
    pipeline = Pipeline(PipelineNode('logit', nodes_from=[PipelineNode('logit')]))
    calls = []
    original_fit = Model.fit

    def fit(self, **kwargs):
        calls.append(kwargs['descriptive_id'])
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', fit)
    result = pipeline.cross_fit(data, cv_folds=3, output_modes=('labels', 'full_probs'),
                                time_constraint=time_constraint)

    assert isinstance(result, CrossFitResult)
    assert len(calls) == 6
    assert result.predictions['labels'].predict.shape == (30,)
    assert result.predictions['full_probs'].predict.shape == (30, 2)
    assert all(np.array_equal(output.idx, data.idx) for output in result.predictions.values())
    assert torch.equal(result.reference.target, data.target)
    assert torch.equal(data.features, before.features)
    assert torch.equal(data.target, before.target)
    assert not pipeline.is_fitted
    assert all(node.fitted_operation is None for node in pipeline.nodes)
    with pytest.raises(FedotValidationError, match='not fitted'):
        pipeline.predict(data)


def test_cross_fit_preserves_existing_inference_state():
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table,
                      torch.arange(24, dtype=torch.float64).reshape(12, 2),
                      target=torch.arange(12, dtype=torch.float64), idx=np.arange(12))
    pipeline = Pipeline(PipelineNode('ridge'))
    fitted = object()
    pipeline.root_node.fitted_operation = fitted

    result = pipeline.cross_fit(data, cv_folds=3)

    assert result.predictions['default'].predict.shape[0] == 12
    assert pipeline.root_node.fitted_operation is fitted
    pipeline.unfit()
    assert not pipeline.is_fitted
