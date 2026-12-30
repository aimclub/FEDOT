from types import SimpleNamespace

import numpy as np
import pytest

from fedot import create_data

from fedot.api.api_utils.predefined_model import PredefinedModel


@pytest.mark.unit
def test_predefined_model_fit_uses_pipeline_tensor_runtime(monkeypatch):
    captured = {}

    class FakePipeline:
        def fit(self, data, n_jobs):
            captured['data'] = data
            captured['n_jobs'] = n_jobs

    monkeypatch.setattr(
        PredefinedModel,
        '_get_pipeline',
        lambda self: FakePipeline())

    model = PredefinedModel(
        predefined_model='logit',
        data=SimpleNamespace(task=SimpleNamespace(task_type='classification')),
        log=SimpleNamespace(message=lambda *args, **kwargs: None),
        n_jobs=3,
    )

    result = model.fit()

    assert isinstance(result, FakePipeline)
    assert captured == {'data': model.data, 'n_jobs': 3}


def _data_with_missing_values():
    features = np.array([[1., 2.], [np.nan, 3.], [4., 5.], [6., 7.]])
    return create_data(features, target=np.array([0, 1, 0, 1]), use_cache=False)


@pytest.mark.unit
def test_predefined_model_name_stays_bare_without_missing_values():
    data = create_data(np.array([[1., 2.], [2., 3.], [4., 5.], [6., 7.]]), target=np.array([0, 1, 0, 1]),
                       use_cache=False)
    assert [node.name for node in PredefinedModel('logit', data, log=None).pipeline.nodes] == ['logit']


@pytest.mark.unit
def test_predefined_model_name_gets_optional_preprocessing():
    pipeline = PredefinedModel('logit', _data_with_missing_values(), log=None).pipeline
    assert [node.name for node in pipeline.nodes] == ['logit', 'optional_preprocessing']


@pytest.mark.unit
def test_predefined_pipeline_without_imputation_is_rejected_for_missing_values():
    with pytest.raises(ValueError, match='missing values'):
        PredefinedModel('logit', _data_with_missing_values(), log=None, use_optional_preprocessing=False)
