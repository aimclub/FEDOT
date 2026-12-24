"""H118. Confirm validation at a native wall-clock stop independently."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest


if sys.platform == 'win32':
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('adaptive_lightgbm',
        Path(__file__).resolve().parents[3] / 'fedot/api/experimental/adaptive_lightgbm.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    del sys.modules[spec.name]
    _pilot = module._pilot
else:
    from fedot.api.experimental.adaptive_lightgbm import _pilot


@pytest.mark.parametrize('rate', [.075, .1])
def test_exact_last_value(rate):
    model = SimpleNamespace(booster_=SimpleNamespace(current_iteration=lambda: 3),
                            evals_result_={'valid_0': {'multi_logloss': [.6, .5]}},
                            best_iteration_=3, best_score_={'valid_0': {'multi_logloss': .53}})
    decision = _pilot(model, rate, 10)
    assert (decision.rounds, decision.evaluated, decision.loss) == (3, 3, .53)
    model.evals_result_['valid_0']['multi_logloss'].extend([.49, .54])
    assert _pilot(model, rate, 10).loss == .49


@pytest.mark.parametrize('best,actual,score', [
    (2, 3, .33), (4, 4, .2), (3, 3, None), (3, 3, np.nan), (3, 3, -.3), (3, 3, np.inf),
])
def test_reject_unconfirmed(best, actual, score):
    model = SimpleNamespace(booster_=SimpleNamespace(current_iteration=lambda: actual),
                            evals_result_={'valid_0': {'binary_logloss': [.6, .5]}},
                            best_iteration_=best, best_score_={'valid_0': {'binary_logloss': score}})
    with pytest.raises(ValueError):
        _pilot(model, .1, 2)


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host FEDOT callback')
@pytest.mark.parametrize('k', [2, 5])
def test_native_exception(k):
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        _LightGBMFitTimeLimitCallback,
    )
    from lightgbm import LGBMClassifier
    x = np.random.RandomState(104918).normal(size=(600, 5))
    y = np.arange(600) % k
    cb = _LightGBMFitTimeLimitCallback(1e-12)
    model = LGBMClassifier(n_jobs=8, n_estimators=100, verbosity=-1)
    model.fit(x[:500], y[:500], eval_set=[(x[500:], y[500:])], callbacks=[cb])
    assert cb.stopped and model.best_iteration_ == 2
    assert len(next(iter(model.evals_result_['valid_0'].values()))) == 1
    pilot = _pilot(model, .1, k)
    predicted = model.predict_proba(x[500:])
    assert pilot.rounds == pilot.evaluated == 2
    assert abs(pilot.loss + np.log(predicted[np.arange(100), y[500:]]).mean()) < 1e-10
