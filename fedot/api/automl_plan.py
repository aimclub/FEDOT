"""Run plan of one AutoML fit: the run-level decisions that a meta-learner may change.

The default plan reproduces the built-in rules, so ``Fedot`` behaves as before unless a plan is given.
``Fedot(automl_plan=...)`` accepts a plan or a planner: a callable that builds the plan from the
:class:`DataProfile` of the training data when ``fit`` starts. Decision points read the active plan
through :func:`current_plan` instead of their own constants. Plans serialize to dictionaries, so every
run can record the plan it used, which is how a meta-dataset for a learned planner is collected.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import numpy as np
import torch

from fedot.core.data.tensor_data.tensor_data import TensorData


@dataclass(frozen=True)
class SearchPlan:
    """Search decisions; ``None`` keeps the value of the regular Fedot parameters and rules."""
    # Single-model pipelines that start the search instead of the default initial assumptions.
    initial_operations: Optional[Tuple[str, ...]] = None
    # Models added to the preset pool, for example networks that are not in the default pool.
    extra_operations: Tuple[str, ...] = ()
    # Run the composition even when the fit time of the initial assumption suggests skipping it.
    always_compose: bool = False
    # Keep the requested population and folds instead of reducing them for expensive data.
    fixed_budget: bool = False
    cv_folds: Optional[int] = None
    pop_size: Optional[int] = None
    with_tuning: Optional[bool] = None
    max_pipeline_fit_time: Optional[float] = None


@dataclass(frozen=True)
class SamplingPlan:
    """Search on a sample of the training rows and fit the final pipeline on ``final_rows`` rows."""
    # 'random' (rare classes are kept whole) or the name of a Sampling-Zoo subset strategy.
    strategy: str = 'random'
    rows: int = 20000
    # Rows for the final fit, drawn the same way from all training rows; None reuses the search rows.
    final_rows: Optional[int] = None
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AutoMLPlan:
    search: SearchPlan = SearchPlan()
    sampling: Optional[SamplingPlan] = None
    # Who produced the plan: 'default', 'rules', a meta-learner or an experiment name.
    source: str = 'default'

    def fedot_params(self) -> Dict[str, Any]:
        """Regular Fedot parameters set by the plan."""
        names = ('cv_folds', 'pop_size', 'with_tuning', 'max_pipeline_fit_time')
        return {name: getattr(self.search, name) for name in names if getattr(self.search, name) is not None}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'AutoMLPlan':
        search = dict(data.get('search') or {})
        for key in ('initial_operations', 'extra_operations'):
            if search.get(key) is not None:
                search[key] = tuple(search[key])
        sampling = data.get('sampling')
        return AutoMLPlan(search=SearchPlan(**search),
                          sampling=None if sampling is None else SamplingPlan(**sampling),
                          source=data.get('source', 'default'))


@dataclass(frozen=True)
class DataProfile:
    """Meta-features of the training data that a planner sees before the run."""
    task: str
    rows: int
    features: int
    classes: Optional[int] = None
    minority_share: Optional[float] = None
    # Regression: the largest distance from the median in units of its 99.9% quantile.
    target_outlier_ratio: Optional[float] = None
    target_skew: Optional[float] = None
    # Regression: share of the most frequent target value.
    target_mode_share: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


Planner = Callable[[DataProfile], AutoMLPlan]

DEFAULT_PLAN = AutoMLPlan()
_ACTIVE: ContextVar[AutoMLPlan] = ContextVar('automl_plan', default=DEFAULT_PLAN)


def current_plan() -> AutoMLPlan:
    return _ACTIVE.get()


@contextmanager
def use_plan(plan: AutoMLPlan) -> Iterator[AutoMLPlan]:
    token = _ACTIVE.set(plan)
    try:
        yield plan
    finally:
        _ACTIVE.reset(token)


def _random_positions(target: Optional[np.ndarray], total: int, rows: int, seed: int,
                      rare_class_rows: int) -> np.ndarray:
    """Uniform rows; in classification every class with at most ``rare_class_rows`` rows is kept whole.

    A uniform sample of a large table can lose classes with a few rows, and such a class is then
    never predicted.
    """
    rng = np.random.default_rng(seed)
    if target is None:
        return np.sort(rng.choice(total, size=rows, replace=False))
    _, inverse, counts = np.unique(target, return_inverse=True, return_counts=True)
    rare = np.isin(inverse, np.flatnonzero(counts <= rare_class_rows))
    kept, rest = np.flatnonzero(rare), np.flatnonzero(~rare)
    chosen = rng.choice(rest, size=min(max(rows - len(kept), 0), len(rest)), replace=False)
    return np.sort(np.concatenate([kept, chosen]))


def sample_rows(data: TensorData, sampling: SamplingPlan, rows: int, is_classification: bool,
                seed: int = 42, rare_class_rows: int = 100) -> TensorData:
    """Rows of ``data`` selected by the sampling strategy of the plan; all rows if there are fewer."""
    total = len(data.features)
    if total <= rows:
        return data
    target = data.target.detach().cpu().numpy().reshape(-1)
    if sampling.strategy == 'random':
        positions = _random_positions(target if is_classification else None, total, rows, seed, rare_class_rows)
    else:
        import pandas as pd
        from sampling_zoo.core.api.api_main import SamplingStrategyFactory

        kwargs = {'sample_size': rows, 'random_state': seed, **sampling.params}
        _, positions = SamplingStrategyFactory().fit_transform(
            strategy_type=sampling.strategy, data=pd.DataFrame(data.features.detach().cpu().numpy()),
            target=target, strategy_kwargs=kwargs, fit_kwargs={}, return_strategy=True)
        positions = np.unique(np.asarray(positions, dtype=np.int64))
    return data.subset_rows(torch.as_tensor(positions, device=data.features.device))
