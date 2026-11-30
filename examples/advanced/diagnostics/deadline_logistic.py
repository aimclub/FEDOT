"""Diagnostic-only, worker-local SciPy callback; no installed-source mutation.

SciPy >=1.12 returns the last valid iterate after callback StopIteration.
Deadline is checked at accepted iteration boundaries, not inside a line search.
"""
import functools
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import _logistic

ORIGINAL_PATH = _logistic._logistic_regression_path


def deadline_path(*args, deadline, started, trace_dir, **kwargs):
    # Called inside the existing joblib optimizer worker. Parent monkeypatches
    # cannot otherwise instrument scipy imported by a fresh loky subprocess.
    original_minimize = _logistic.optimize.minimize
    trace_dir = Path(trace_dir)

    def observed_minimize(*a, **kw):
        assert kw.get('method') == 'L-BFGS-B' and kw.get('callback') is None
        entered = time.monotonic()-started
        callbacks = []
        stopped = False

        def callback(xk):
            nonlocal stopped
            now = time.monotonic()
            callbacks.append(now-started)
            if now >= deadline:
                stopped = True
                raise StopIteration

        kw['callback'] = callback
        result = original_minimize(*a, **kw)
        with (trace_dir/'optimizer.npz').open('xb') as f:
            np.savez_compressed(f, x=result.x)
        record = dict(pid=os.getpid(), started=started, deadline=deadline,
                      entered_elapsed=entered, callbacks=callbacks, budget_stopped=stopped,
                      status=int(result.status), success=bool(result.success), message=str(result.message),
                      nit=int(result.nit), nfev=int(result.nfev), ended_elapsed=time.monotonic()-started)
        with (trace_dir/'optimizer.json').open('x') as f:
            json.dump(record, f, indent=2, allow_nan=False)
        return result

    _logistic.optimize.minimize = observed_minimize
    try:
        return ORIGINAL_PATH(*args, **kwargs)
    finally:
        _logistic.optimize.minimize = original_minimize


def fit_deadline(model, x, y, *, deadline, started, trace_dir):
    original = _logistic._logistic_regression_path
    assert original is ORIGINAL_PATH  # exclusive single model, no nested hooks
    _logistic._logistic_regression_path = functools.partial(
        deadline_path, deadline=deadline, started=started, trace_dir=str(trace_dir))
    try:
        return model.fit(x, y)
    finally:
        _logistic._logistic_regression_path = original
