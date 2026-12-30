import numpy as np
import pytest
import torch

from fedot.api.api_utils.automl_plan_rules import FINAL_ROWS, SEARCH_ROWS, profile_data, suggest_plan
from fedot.api.automl_plan import DataProfile, SamplingPlan
from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def _tensor_data(target, task):
    rows = len(target)
    return TensorData(state=StateEnum.FIT, features=torch.zeros(rows, 3), task=Task(task),
                      data_type=DataTypesEnum.tabular, idx=np.arange(rows), target=torch.as_tensor(target))


@pytest.mark.unit
def test_profile_of_classification_data_counts_classes_and_minority_share():
    profile = profile_data(_tensor_data(np.array([0] * 90 + [1] * 8 + [2] * 2), TaskTypesEnum.classification),
                           TaskTypesEnum.classification)

    assert profile == DataProfile(task='classification', rows=100, features=3, classes=3, minority_share=0.02)


@pytest.mark.unit
def test_profile_of_regression_data_describes_the_target_tail():
    target = np.concatenate([np.zeros(500), np.linspace(1, 2, 499), [1000.]])
    profile = profile_data(_tensor_data(target, TaskTypesEnum.regression), TaskTypesEnum.regression)

    assert profile.rows == 1000 and profile.classes is None
    assert profile.target_mode_share == 0.5
    assert profile.target_outlier_ratio > 5 and profile.target_skew > 5


_RANDOM = SamplingPlan(strategy='random', rows=SEARCH_ROWS, final_rows=FINAL_ROWS)
_LEVERAGE = SamplingPlan(strategy='leverage_subset', rows=SEARCH_ROWS)


# Meta-features of the AutoML Benchmark datasets the rules were derived from, with the plan that was best there.
@pytest.mark.unit
@pytest.mark.parametrize('profile, sampling', [
    (DataProfile('classification', 880_000, 28, classes=2, minority_share=0.47), None),  # Higgs
    (DataProfile('classification', 515_690, 57, classes=2, minority_share=0.036), None),  # porto-seguro
    (DataProfile('classification', 82_431, 49, classes=3, minority_share=0.11), None),  # Diabetes130US
    (DataProfile('classification', 502_910, 54, classes=7, minority_share=0.0047), _RANDOM),  # covertype
    (DataProfile('regression', 152_538, 130, target_outlier_ratio=5.4, target_skew=3.8,
                 target_mode_share=0.0006), None),  # Allstate
    (DataProfile('regression', 504_925, 77, target_outlier_ratio=10.0, target_skew=18.4,
                 target_mode_share=0.036), _LEVERAGE),  # Buzz
    (DataProfile('regression', 503_651, 18, target_outlier_ratio=11.0, target_skew=14.9,
                 target_mode_share=0.15), _RANDOM),  # nyc-taxi
    (DataProfile('regression', 340_000, 100, target_outlier_ratio=1.3, target_skew=-1.7,
                 target_mode_share=0.076), _RANDOM),  # Yolanda
    (DataProfile('ts_forecasting', 900_000, 1), None),
])
def test_rule_based_planner_reproduces_the_best_observed_plan(profile, sampling):
    plan = suggest_plan(profile)

    assert plan.sampling == sampling
    assert plan.source == 'rules'
    assert plan.fedot_params() == {}
