import torch
from sklearn.datasets import make_regression

from fedot import Fedot
from fedot.core.pipelines.pipeline_builder import PipelineBuilder


def test_reproducibility():
    features, target = make_regression(n_samples=120, random_state=42)
    model = Fedot(problem='regression', seed=42)
    pipeline = PipelineBuilder().add_node('scaling').add_node('ridge').build()

    def fit_predict():
        train = model.create_data(features[:100], target=target[:100])
        test = model.create_data(features[100:], from_data=train)
        pipeline.fit_from_scratch(train)
        return pipeline.predict(test).predict

    first = fit_predict()
    pipeline.unfit()
    torch.testing.assert_close(first, fit_predict())
