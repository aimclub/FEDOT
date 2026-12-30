from sklearn.metrics import roc_auc_score as roc_auc

from examples.real_cases.data.data_utils import get_scoring_case_data_paths
from fedot import create_data
from fedot.core.backend.array_conversions import as_numpy
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.utilities.project_import_export import export_project_to_zip, import_project_from_zip

if __name__ == '__main__':
    train_file_path, test_file_path = get_scoring_case_data_paths()
    train_data = create_data(train_file_path, target='target')
    test_data = create_data(test_file_path, target='target', from_data=train_data)

    pipeline = Pipeline(PipelineNode('rf'))

    # Export project to zipfile to directory
    export_project_to_zip(zip_name='example', opt_history=None,
                          pipeline=pipeline, train_data=train_data, test_data=test_data)

    # Import project from zipfile to pipeline and TensorData objects.
    pipeline, train_data, test_data, opt_history = \
        import_project_from_zip('example')

    pipeline.fit(train_data)
    prediction = pipeline.predict(test_data, output_mode='probs')

    print(roc_auc(as_numpy(test_data.target), as_numpy(prediction.predict)))
