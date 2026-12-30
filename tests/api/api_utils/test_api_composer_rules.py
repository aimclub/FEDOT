from datetime import timedelta

import pytest

from fedot.api.api_utils.api_composer_rules import (
    CompositionBudgetPlan, build_cache_init_plan, build_tuner_plan, plan_composition_budget
)


def test_build_cache_init_plan_normalizes_flags_and_carries_dir():
    plan = build_cache_init_plan(
        use_operations_cache=True,
        use_predictions_cache=True,
        cache_dir='cache',
        use_stats=True,
    )

    assert plan.use_operations_cache is True
    assert plan.use_predictions_cache is True
    assert plan.cache_dir == 'cache'
    assert plan.use_stats is True


def test_build_tuner_plan_is_deterministic_and_clamps_timeout():
    plan = build_tuner_plan(
        metrics=['f1', 'roc_auc'], timeout_minutes=-3, iterations=42)

    assert plan.metric == 'f1'
    assert plan.iterations == 42
    assert plan.timeout_minutes == 0.0


def test_build_tuner_plan_bounds_expensive_cv_trials():
    plan = build_tuner_plan(metrics=['f1'], timeout_minutes=16, iterations=42, cv_folds=5, initial_fold_seconds=43)

    assert plan.cv_folds == 3
    assert plan.evaluation_time_constraint == timedelta(seconds=240)
    assert plan.timeout_minutes == 8


def test_build_tuner_plan_keeps_cheap_cv_unbounded():
    plan = build_tuner_plan(metrics=['f1'], timeout_minutes=16, iterations=42, cv_folds=5, initial_fold_seconds=2)

    assert (plan.cv_folds, plan.evaluation_time_constraint, plan.timeout_minutes) == (5, None, 16)
    complex_plan = build_tuner_plan(metrics=['f1'], timeout_minutes=16, iterations=42, cv_folds=5,
                                    initial_fold_seconds=2, complex_pipeline=True)
    assert complex_plan.evaluation_time_constraint == timedelta(seconds=240)


def test_composition_budget_reserves_tuning_and_bounds_expensive_candidates():
    plan = plan_composition_budget(with_tuning=True, total_minutes=54, composing_minutes=32.4,
                                   estimated_cv_seconds=388.4, cv_folds=5, pop_size=20, n_jobs=8)

    assert plan.composing_minutes == pytest.approx(21.6)
    assert plan.evaluation_time_constraint.total_seconds() == pytest.approx(776.8)
    assert plan.cv_folds == 3
    assert plan.pop_size < 20


@pytest.mark.parametrize('with_tuning, total_minutes, estimated_cv_seconds', [
    (False, 54, 388.4),  # nothing to reserve time for
    (True, None, 388.4),  # unlimited run
    (True, 54, 10),  # cheap CV
])
def test_composition_budget_is_unchanged_when_not_needed(with_tuning, total_minutes, estimated_cv_seconds):
    plan = plan_composition_budget(with_tuning=with_tuning, total_minutes=total_minutes, composing_minutes=32.4,
                                   estimated_cv_seconds=estimated_cv_seconds, cv_folds=5, pop_size=20, n_jobs=8)

    assert plan == CompositionBudgetPlan(32.4, None, 5, 20)


def test_memory_limited_search_gets_a_smaller_population_without_cv_bounds():
    plan = plan_composition_budget(with_tuning=False, total_minutes=54, composing_minutes=54,
                                   estimated_cv_seconds=407, cv_folds=5, pop_size=20, n_jobs=8,
                                   memory_limited=True)

    assert plan.evaluation_time_constraint is None
    assert (plan.composing_minutes, plan.cv_folds) == (54, 5)
    assert plan.pop_size < 20
