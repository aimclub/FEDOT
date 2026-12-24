"""Opt-in H106 rate selection for a single FEDOT LightGBM classification pipeline.

Only the returned pipeline is needed for inference. The two possible pilots use
FEDOT's internal validation set. The refit uses all rows passed to this function.
"""
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import math
import random
import time
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from fedot.core.data.data import InputData
    from fedot.core.pipelines.pipeline import Pipeline


@dataclass(frozen=True)
class Pilot:
    rate: float
    rounds: int
    evaluated: int
    loss: float


@dataclass(frozen=True)
class AdaptiveFit:
    pipeline: 'Pipeline'
    pilots: Tuple[Pilot, ...]
    selected: Pilot
    leaves: int
    refit_rounds: int


def leaf_limit(rows: int) -> int:
    if rows < 1:
        raise ValueError('Empty training data')
    return (16, 32, 64, 32, 64, 128, 244)[bisect_left((5000, 10000, 20000, 50000, 100000, 300000), rows)]


def proposed_rate(rows: int, classes: int) -> float:
    """Trial 48 in its original rule order, with the H75 class-count cap."""
    leaves = leaf_limit(rows)
    if classes < 2:
        raise ValueError('At least two classes required')
    if rows <= 1000:
        rate = .075
    elif rows <= 5000:
        rate = .1
    elif 1280 < rows / leaves <= 1536:
        rate = .075
    elif 20000 < rows <= 50000:
        rate = .2
    elif 65536 < rows <= 100000:
        rate = .075
    else:
        rate = .15
    return min(.1, rate) if classes >= 10 else rate


def should_compare(rate: float, retained: int) -> bool:
    if not 1 <= retained <= 100:
        raise ValueError('Invalid pilot horizon')
    return (rate > .1 and retained == 100) or (rate < .1 and retained < 100)


@contextmanager
def _fit_seed(seed):
    from fedot.core.utils import RandomStateHandler, set_random_seed
    if seed is None:
        yield
        return
    previous = random.getstate(), np.random.get_state(), RandomStateHandler.MODEL_FITTING_SEED
    try:
        set_random_seed(seed)
        yield
    finally:
        random.setstate(previous[0])
        np.random.set_state(previous[1])
        RandomStateHandler.MODEL_FITTING_SEED = previous[2]


def _pilot(model, rate, classes):
    key = 'binary_logloss' if classes == 2 else 'multi_logloss'
    curve = model.evals_result_.get('valid_0', {}).get(key, ())
    rounds = model.booster_.current_iteration()
    if not 1 <= len(curve) <= 100 or not np.isfinite(curve).all() or min(curve) < 0:
        raise ValueError('H106 requires a valid FEDOT stopping split and a finite validation curve')
    if 1 <= rounds <= len(curve):
        return Pilot(rate, rounds, len(curve), float(curve[rounds - 1]))
    # FEDOT's time callback can stop before LightGBM records the current
    # iteration in evals_result_. The exception carries its actual score.
    if rounds == len(curve) + 1 and rounds <= 100 and model.best_iteration_ == rounds:
        score = model.best_score_.get('valid_0', {}).get(key)
        if score is not None and math.isfinite(score) and score >= 0:
            return Pilot(rate, rounds, rounds, float(score))
    raise ValueError('No confirmed validation score for the retained LightGBM iteration')


def fit_adaptive_lightgbm(train: 'InputData', *, n_jobs: int = 1, timeout: float = 3240.,
                          fit_timeout: float = 324., seed: Optional[int] = None,
                          on_fit: Optional[Callable[[str, 'Pipeline'], None]] = None) -> AdaptiveFit:
    """Fit H106 within a shared time budget, with a separate cap per pipeline.

    Pass a single-target classification InputData with enough rows per class for
    FEDOT's validation split. Set the optional FEDOT process seed for sequential
    reproducibility. The observer is called after each fit and is charged to the
    same budget. It should not mutate the pipeline. No test data are accepted.
    """
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.repository.tasks import TaskTypesEnum

    if not all(math.isfinite(x) and x > 0 for x in (timeout, fit_timeout)):
        raise ValueError('Positive finite timeouts required')
    if train.task.task_type != TaskTypesEnum.classification or train.target is None:
        raise ValueError('Labeled classification data required')
    deadline = time.monotonic() + timeout
    rows = len(train.idx)
    if np.asarray(train.target).size != rows:
        raise ValueError('Only single-target classification is supported')
    classes = len(np.unique(train.target))
    proposal = proposed_rate(rows, classes)
    leaves = leaf_limit(rows)

    def fit(name, rate, rounds=None):
        node = PipelineNode('lgbm')
        params = dict(num_leaves=leaves, bagging_freq=1, bagging_fraction=.85,
                      learning_rate=rate, use_eval_set=rounds is None,
                      n_estimators=100 if rounds is None else rounds)
        pipe = Pipeline(node)
        cap = min(fit_timeout, deadline - time.monotonic())
        if cap <= 0:
            raise TimeoutError('H106 budget exhausted before ' + name)
        if classes >= 100:
            # Leave room for model conversion and all-row multiclass prediction.
            params['fit_time_limit'] = .25 * cap
        node.parameters = params
        with _fit_seed(seed):
            pipe.fit(train, n_jobs=n_jobs, time_constraint=timedelta(seconds=cap))
        if on_fit is not None:
            on_fit(name, pipe)
        if time.monotonic() > deadline:
            raise TimeoutError('H106 budget exhausted during ' + name)
        return pipe

    def pilot(name, rate):
        pipe = fit(name, rate)
        return _pilot(pipe.root_node.fitted_operation.model, rate, classes)

    pilots = [pilot('initial', .1)]
    if should_compare(proposal, pilots[0].rounds):
        pilots.append(pilot('proposal', proposal))
    selected = min(pilots, key=lambda p: p.loss)
    pipeline = fit('refit', selected.rate, selected.rounds)
    model = pipeline.root_node.fitted_operation.model
    actual = model.booster_.current_iteration()
    if model.evals_result_ or not 1 <= actual <= selected.rounds:
        raise RuntimeError('Invalid all-row LightGBM refit')
    return AdaptiveFit(pipeline, tuple(pilots), selected, leaves, actual)
