"""Prospective H116 tests. No benchmark inputs."""
import pickle
import random
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

if sys.platform == 'win32':
    # Exercise pure decisions without loading the Linux-only benchmark dependencies.
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('adaptive_lightgbm',
        Path(__file__).resolve().parents[3] / 'fedot/api/experimental/adaptive_lightgbm.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    del sys.modules[spec.name]
    leaf_limit, proposed_rate = module.leaf_limit, module.proposed_rate
    _pilot, should_compare = module._pilot, module.should_compare
else:
    from fedot.api.experimental.adaptive_lightgbm import (
        _fit_seed, _pilot, fit_adaptive_lightgbm, leaf_limit, proposed_rate, should_compare,
    )
from stack_capacity import dataset


def test_transfer():
    from leaf_schedule import arms
    from rate_transfer import rate
    for boundary in [1, 1000, 5000, 10000, 20000, 50000, 65536, 81920, 98304,
                     100000, 163840, 196608, 300000, 312320, 374784]:
        for n in range(max(1, boundary-1), boundary+2):
            leaves = arms(n)['schedule']['num_leaves']
            assert leaves == leaf_limit(n)
            value = rate(n, leaves)
            assert proposed_rate(n, 9) == value
            assert proposed_rate(n, 10) == min(value, .1)


def test_decision():
    for retained in [1, 99, 100]:
        assert should_compare(.075, retained) == (retained < 100)
        assert not should_compare(.1, retained)
        for rate in [.15, .2]:
            assert should_compare(rate, retained) == (retained == 100)
    for n in [0, 101]:
        with pytest.raises(ValueError):
            should_compare(.2, n)
    with pytest.raises(ValueError):
        proposed_rate(0, 2)
    with pytest.raises(ValueError):
        proposed_rate(100, 1)


def test_curve():
    curve = [.7, .4, .45]
    fake = SimpleNamespace(booster_=SimpleNamespace(current_iteration=lambda: 2),
                           evals_result_={'valid_0': {'multi_logloss': curve}})
    assert _pilot(fake, .1, 3).loss == .4
    with pytest.raises(ValueError):
        _pilot(fake, .1, 2)
    curve[2] = np.nan
    with pytest.raises(ValueError):
        _pilot(fake, .1, 3)


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host FEDOT environment')
def test_seed_on_failure():
    from fedot.core.utils import RandomStateHandler
    def state():
        return pickle.dumps((random.getstate(), np.random.get_state(), RandomStateHandler.MODEL_FITTING_SEED))
    old = state()
    with pytest.raises(RuntimeError):
        with _fit_seed(333):
            assert state() != old
            raise RuntimeError
    assert old == state()


def fixture(k=3):
    rng = np.random.RandomState(932)
    x = pd.DataFrame(rng.normal(size=(180, 4)), columns=list('abcd'))
    x['e'] = pd.Categorical(np.arange(180) % 7)
    return x, np.arange(180) % k


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host FEDOT environment')
def test_deadline():
    x, y = fixture()
    train = dataset(x, np.arange(len(y)), y)
    with pytest.raises(TimeoutError):
        fit_adaptive_lightgbm(train, timeout=1e-12)
    with pytest.raises(ValueError):
        fit_adaptive_lightgbm(train, fit_timeout=float('nan'))


@pytest.mark.skipif(sys.platform == 'win32', reason='Frozen Linux runtime with native fit deadlines')
@pytest.mark.parametrize('k', [2, 3])
def test_pipeline(k):
    x, y = fixture(k)
    observed = []
    fit = fit_adaptive_lightgbm(dataset(x, np.arange(len(y)), y), n_jobs=8, seed=104916,
                                on_fit=lambda name, pipe: observed.append(name))
    assert observed == ['initial', 'proposal', 'refit']
    assert fit.selected == min(fit.pilots, key=lambda a: a.loss)
    assert fit.refit_rounds == fit.selected.rounds
    output = fit.pipeline.predict(dataset(x, np.arange(30)), output_mode='full_probs')
    assert output.predict.shape == (30, k) and np.allclose(output.predict.sum(1), 1)


def test_queue(tmp_path):
    import json
    from pathlib import Path
    from unittest.mock import patch
    import run_integrated_h106 as r
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h116-integrated-h106-plan.json'
    plan = json.loads(path.read_text())
    batches = [r.jobs(plan, h) for h in r.queue.HOSTS]
    assert len({r.queue.run_name(job) for batch in batches for job in batch}) == 780
    for batch in batches:
        for a, b in zip(batch[::2], batch[1::2]):
            assert a['task'] == b['task'] and a['fold'] == b['fold'] and a['seed'] == b['seed']
            assert a['side'] != b['side']
            args = r.command(tmp_path, tmp_path, tmp_path, a)
            assert '--extra=f._h106=' + str(a['side'] == 'candidate').lower() in args
            assert '--extra=seed=' + str(104916+a['fold']) in args
    with patch('time.strftime', return_value=r.CUTOFF), pytest.raises(TimeoutError):
        list(r.Limited(batches[0]))


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host transport preflight')
def test_smoke_audit(tmp_path):
    import json
    from pathlib import Path
    import shutil
    from audit_integrated_h106 import training
    base = Path(__file__).resolve().parent/'preflight/transport1'
    if not base.exists():
        pytest.skip('No retained smoke artifacts')
    a = training(base/'baseline', False, 104916)
    b = training(base/'candidate', True, 104916)
    assert a['split'] == b['split'] and b['pilots'] == 2
    path = tmp_path/'invalid'
    shutil.copytree(base/'candidate', path)
    file = path/'training.json'
    info = json.loads(file.read_text())
    info['selected'] = .15
    file.write_text(json.dumps(info))
    with pytest.raises(AssertionError):
        training(path, True, 104916)
