from datetime import timedelta

import numpy as np
import pytest
import torch

from fedot.api.api_utils.assumptions.task_assumptions import planned_builders
from fedot.api.automl_plan import (
    DEFAULT_PLAN,
    AutoMLPlan,
    SamplingPlan,
    SearchPlan,
    current_plan,
    sample_rows,
    use_plan,
)
from fedot.api.time import ApiTime
from fedot.core.data.common.enums import StateEnum
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


def _tensor_data(target, task=TaskTypesEnum.classification):
    rows = len(target)
    return TensorData(state=StateEnum.FIT, features=torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2),
                      task=Task(task), data_type=DataTypesEnum.tabular, idx=np.arange(rows),
                      target=torch.as_tensor(target))


@pytest.mark.unit
def test_default_plan_keeps_fedot_parameters_and_is_active_outside_a_fit():
    assert DEFAULT_PLAN.fedot_params() == {}
    assert current_plan() is DEFAULT_PLAN


@pytest.mark.unit
def test_plan_round_trips_through_a_dictionary():
    plan = AutoMLPlan(search=SearchPlan(initial_operations=('lgbm', 'tabm'), extra_operations=('tabm',),
                                        cv_folds=3, with_tuning=False),
                      sampling=SamplingPlan(strategy='leverage_subset', rows=1000, final_rows=4000),
                      source='rules')

    assert AutoMLPlan.from_dict(plan.to_dict()) == plan
    assert plan.fedot_params() == {'cv_folds': 3, 'with_tuning': False}


@pytest.mark.unit
def test_use_plan_activates_the_plan_only_inside_its_scope():
    plan = AutoMLPlan(search=SearchPlan(initial_operations=('logit',), always_compose=True))

    with use_plan(plan):
        assert current_plan() is plan
        assert [builder.build().root_node.operation.operation_type for builder in planned_builders()] == ['logit']
    assert current_plan() is DEFAULT_PLAN
    assert planned_builders() == []


@pytest.mark.unit
def test_always_compose_overrides_the_initial_fit_time_rule():
    timer = ApiTime(time_for_automl=1, with_tuning=False)
    timer.assumption_fit_spend_time = timedelta(minutes=10)

    assert not timer.have_time_for_composing(pop_size=20, n_jobs=1)
    with use_plan(AutoMLPlan(search=SearchPlan(always_compose=True))):
        assert timer.have_time_for_composing(pop_size=20, n_jobs=1)


@pytest.mark.unit
def test_random_rows_keep_rare_classes_whole():
    target = np.array([0] * 950 + [1] * 45 + [2] * 5)
    sampled = sample_rows(_tensor_data(target), SamplingPlan(rows=100), rows=100, is_classification=True,
                          rare_class_rows=50)
    labels = sampled.target.numpy()

    assert len(labels) == 100
    assert (labels == 1).sum() == 45 and (labels == 2).sum() == 5


@pytest.mark.unit
def test_sample_rows_is_deterministic_and_keeps_small_data():
    data = _tensor_data(np.linspace(0, 1, 500), task=TaskTypesEnum.regression)
    first = sample_rows(data, SamplingPlan(), rows=50, is_classification=False, seed=3)
    second = sample_rows(data, SamplingPlan(), rows=50, is_classification=False, seed=3)

    torch.testing.assert_close(first.features, second.features)
    assert len(first.features) == 50
    assert sample_rows(data, SamplingPlan(), rows=500, is_classification=False) is data
