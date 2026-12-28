import zipfile

import numpy as np
import pytest
import pandas as pd
import torch

from fedot import Fedot, create_data
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.utilities.project_import_export import export_project_to_zip, import_project_from_zip

FEATURES = pd.DataFrame({'num': [1., 2., 3., 4., 5., 6., 7., 8.], 'city': list('abababab')})
TARGET = np.array([0, 1, 0, 1, 0, 1, 0, 1])


def test_export_import_project_correctly(tmp_path):
    path_to_zip = tmp_path / 'tiny_classification.zip'
    train_data = create_data(FEATURES, target=TARGET, use_cache=False)
    test_data = create_data(FEATURES, from_data=train_data)
    pipeline = Pipeline(PipelineNode('logit'))

    export_project_to_zip(zip_name=path_to_zip, opt_history=None, pipeline=pipeline,
                          train_data=train_data, test_data=test_data, log_file_name=None)

    with zipfile.ZipFile(path_to_zip) as zip_object:
        actual = {file.filename for file in zip_object.infolist()}
    assert actual == {'train_data.pt', 'test_data.pt', 'pipeline/', 'pipeline/pipeline.json'}

    pipeline, imported_train, imported_test, opt_history = import_project_from_zip(path_to_zip)

    assert opt_history is None
    assert imported_train == train_data and imported_test == test_data
    assert imported_train.preparation_state == train_data.preparation_state
    pipeline.fit(imported_train)
    assert pipeline.predict(imported_test).predict.shape == (8,)


def test_export_import_api_correctly(tmp_path):
    path_to_zip = tmp_path / 'api_classification.zip'
    api = Fedot(problem='classification')
    api.fit(create_data(FEATURES, target=TARGET, use_cache=False), predefined_model='logit')
    expected = api.predict(FEATURES).predict

    api.export_as_project(path_to_zip)
    new_api = Fedot(problem='classification')
    new_api.import_as_project(path_to_zip)

    assert torch.equal(new_api.prediction.predict, expected)
    assert torch.equal(new_api.predict(FEATURES).predict, expected)
    assert new_api.train_data is not None and new_api.test_data is not None


def test_import_of_a_csv_project_names_the_fedot_version_to_use(tmp_path):
    path_to_zip = tmp_path / 'old_project.zip'
    with zipfile.ZipFile(path_to_zip, 'w') as zip_object:
        zip_object.writestr('pipeline/pipeline.json', '{}')
        zip_object.writestr('train_data.csv', 'idx,feature,target\n0,1,0\n')

    with pytest.raises(ValueError, match=r'Import it with FEDOT 0\.7\.5'):
        import_project_from_zip(path_to_zip)
