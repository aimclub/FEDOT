import pytest

from fedot.core.pipelines.pipeline_builder import PipelineBuilder
from fedot.core.pipelines.verification import rules_by_task, verify_pipeline
from fedot.core.pipelines.verification_rules import has_imputation_before_missing_values
from fedot.core.repository.tasks import TaskTypesEnum

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('builder', [
    PipelineBuilder().add_node('optional_preprocessing').add_node('logit'),
    PipelineBuilder().add_node('resample').add_node('optional_preprocessing').add_node('logit'),
    PipelineBuilder().add_node('resample/rows').add_node('optional_preprocessing/impute').add_node('logit'),
    PipelineBuilder().add_node('optional_preprocessing').add_branch('pca', 'rf').join_branches('logit'),
    PipelineBuilder().add_node('optional_preprocessing', params={'auto': False, 'imputation_method': 'median'})
    .add_node('logit'),
])
def test_pipelines_imputing_every_data_path_are_valid(builder):
    assert has_imputation_before_missing_values(builder.build())


@pytest.mark.parametrize('builder', [
    PipelineBuilder().add_node('logit'),
    PipelineBuilder().add_node('resample').add_node('logit'),
    PipelineBuilder().add_node('optional_preprocessing').add_node('pca').add_node('logit', branch_idx=1)
    .join_branches('rf'),
    PipelineBuilder().add_node('optional_preprocessing', params={'imputation_method': 'none'}).add_node('logit'),
])
def test_pipelines_with_a_raw_data_path_are_rejected(builder):
    with pytest.raises(ValueError, match='missing values'):
        has_imputation_before_missing_values(builder.build())


def test_imputation_rule_is_selected_only_for_missing_values():
    assert has_imputation_before_missing_values in rules_by_task(TaskTypesEnum.classification, missing_values=True)
    assert has_imputation_before_missing_values not in rules_by_task(TaskTypesEnum.classification)
    pipeline = PipelineBuilder().add_node('logit').build()
    assert verify_pipeline(pipeline, task_type=TaskTypesEnum.classification)
    assert not verify_pipeline(pipeline, task_type=TaskTypesEnum.classification, missing_values=True)
