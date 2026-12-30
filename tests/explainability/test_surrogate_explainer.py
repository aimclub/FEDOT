import numpy as np
import pytest
import torch

from fedot.api.create_data import create_data
from fedot.explainability.explainers import explain_pipeline
from fedot.explainability.surrogate_explainer import get_simple_pipeline


@pytest.mark.parametrize('task, model', [('classification', 'rf'), ('regression', 'rfr')])
def test_surrogate_explainer_uses_tensor_data_without_mutating_it(task, model):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 3))
    target = (features[:, 0] > 0).astype(int) if task == 'classification' else features @ np.array([1.0, -2.0, 0.5])
    data = create_data(features, target=target, task=task)
    original_target = data.target.clone()
    pipeline = get_simple_pipeline(model)
    pipeline.fit(data)

    explainer = explain_pipeline(pipeline, data=data, method='surrogate_dt', visualization=False)

    assert explainer.surrogate.is_fitted
    assert 0 < explainer.score <= 1
    torch.testing.assert_close(data.target, original_target)
