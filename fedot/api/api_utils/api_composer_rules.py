from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Optional, Sequence

from fedot.api.api_utils.assumptions.memory_safety import bounded_population_size
from fedot.api.api_utils.assumptions.tuning_budget import bounded_composition_resources, bounded_tuning_resources

# Expensive evolutionary CV keeps at most this many folds to compare more candidates in the same time.
MAX_FOLDS_FOR_EXPENSIVE_COMPOSITION = 3


@dataclass(frozen=True)
class CacheInitPlan:
    use_operations_cache: bool
    use_predictions_cache: bool
    cache_dir: str | None
    use_stats: bool


@dataclass(frozen=True)
class TunerPlan:
    metric: Any
    iterations: int
    timeout_minutes: float
    cv_folds: Optional[int] = None
    evaluation_time_constraint: Optional[timedelta] = None


@dataclass(frozen=True)
class CompositionBudgetPlan:
    """Composition limits; ``evaluation_time_constraint`` is ``None`` when the budget is unchanged."""
    composing_minutes: Optional[float]
    evaluation_time_constraint: Optional[timedelta]
    cv_folds: Optional[int]
    pop_size: Optional[int]


def build_cache_init_plan(use_operations_cache: bool,
                          use_predictions_cache: bool,
                          cache_dir,
                          use_stats: bool) -> CacheInitPlan:
    return CacheInitPlan(
        use_operations_cache=bool(use_operations_cache),
        use_predictions_cache=bool(use_predictions_cache),
        cache_dir=cache_dir,
        use_stats=bool(use_stats),
    )


def build_tuner_plan(metrics: Sequence[Any], timeout_minutes: float, iterations: int,
                     cv_folds: Optional[int] = None, initial_fold_seconds: float = 0.,
                     complex_pipeline: bool = False) -> TunerPlan:
    """Tuner settings; an expensive CV trial gets fewer folds, a limit and a reserve for the final check."""
    timeout_minutes = max(0.0, timeout_minutes)
    bounds = bounded_tuning_resources(timeout_minutes * 60, initial_fold_seconds, cv_folds,
                                      complex_pipeline=complex_pipeline)
    if bounds is None:
        return TunerPlan(metric=metrics[0], iterations=iterations, timeout_minutes=timeout_minutes,
                         cv_folds=cv_folds)
    search_seconds, evaluation_seconds, folds = bounds
    return TunerPlan(metric=metrics[0], iterations=iterations, timeout_minutes=search_seconds / 60,
                     cv_folds=folds, evaluation_time_constraint=timedelta(seconds=evaluation_seconds))


def plan_composition_budget(with_tuning: bool,
                            total_minutes: Optional[float],
                            composing_minutes: Optional[float],
                            estimated_cv_seconds: float,
                            cv_folds: Optional[int],
                            pop_size: Optional[int],
                            n_jobs: int,
                            memory_limited: bool = False) -> CompositionBudgetPlan:
    """Reserve tuning time and bound one candidate's evaluation when evolutionary CV is expensive.

    The composing deadline is checked between evaluations, so one long CV evaluation could
    otherwise consume the tuning time. Fewer folds and a smaller population keep several
    generations feasible within the shorter composing time. A memory-limited search also
    gets the smaller population.
    """
    bounds = None
    if with_tuning and total_minutes is not None and composing_minutes is not None:
        bounds = bounded_composition_resources(total_minutes * 60, composing_minutes * 60, estimated_cv_seconds)
    if bounds is None:
        if memory_limited and composing_minutes is not None and pop_size is not None:
            pop_size = bounded_population_size(pop_size, n_jobs, composing_minutes * 60, estimated_cv_seconds)
        return CompositionBudgetPlan(composing_minutes, None, cv_folds, pop_size)
    composing_seconds, evaluation_seconds = bounds
    if cv_folds is not None and cv_folds > MAX_FOLDS_FOR_EXPENSIVE_COMPOSITION:
        cv_folds = MAX_FOLDS_FOR_EXPENSIVE_COMPOSITION
    if pop_size is not None:
        pop_size = bounded_population_size(pop_size, n_jobs, composing_seconds, estimated_cv_seconds)
    return CompositionBudgetPlan(composing_seconds / 60, timedelta(seconds=evaluation_seconds), cv_folds, pop_size)
