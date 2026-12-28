import numpy as np
from sklearn.metrics import roc_auc_score

from fedot import create_data

from fedot.core.data.split.data_split import train_test_data_setup
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from test.integration.models.test_split_train_test import get_synthetic_input_data


def generate_pipeline() -> Pipeline:
    node_scaling = PipelineNode('scaling')
    node_first = PipelineNode('kmeans', nodes_from=[node_scaling])
    node_second = PipelineNode('kmeans', nodes_from=[node_scaling])
    node_root = PipelineNode('logit', nodes_from=[node_first, node_second])
    pipeline = Pipeline(node_root)
    return pipeline


def test_pipeline_with_clusters_fit_correct():
    scores = []

    # mean ROC AUC is analysed because of stochastic clustering
    for _ in range(5):
        data = get_synthetic_input_data(n_samples=10000)

        pipeline = generate_pipeline()
        train_data, test_data = train_test_data_setup(data)

        train = create_data(train_data.features, target=train_data.target)
        pipeline.fit(train)
        prediction = pipeline.predict(create_data(test_data.features, from_data=train))
        scores.append(roc_auc_score(test_data.target, prediction.predict))

    roc_threshold = 0.5
    assert np.mean(scores) > roc_threshold
