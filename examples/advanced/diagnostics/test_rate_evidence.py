import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

from rate_evidence import arms, audit, base, experiment
from run_rate_evidence import command, jobs, queue


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    plan = here/'protocol.json'
    if not plan.exists():
        plan = here.parents[2]/'docs/source/benchmarks/h72-rate-plan.json'
    plan = json.loads(plan.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [13, 13, 12]
    assert len({j['task'] for batch in batches for j in batch}) == 38
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h72.small.Australian.fold3.rates' in args
    assert '--extra=seed=104732' in args


@pytest.mark.parametrize('n,a,b', [(10000, .01, .02), (20000, .02, .03),
                                   (100000, .03, .04), (300000, .04, .05)])
def test_steps(n, a, b):
    for size, r in [(n, a), (n+1, b)]:
        cells = arms(size)
        assert [p['learning_rate'] for p in cells.values()] == [r, .075, .15, .2]
        assert all(p['bagging_freq'] == 1 and p['num_leaves'] == base.arms(size)['schedule']['num_leaves']
                   for p in cells.values())


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 500), (5, 600), (2, 10002)])
def test_real_rates(tmp_path, k, n):
    import leaf_sampling
    x = pd.DataFrame(np.random.RandomState(104872+k).normal(size=(n+60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n+60) % 7)
    y = np.arange(n+60) % k
    x['a'] += y
    ref = tmp_path/'control'
    ref.mkdir()
    leaf_sampling.experiment(x[:n], y[:n], x[n:], ref)
    experiment(x[:n], y[:n], x[n:], tmp_path)
    r = audit(tmp_path, ref)
    assert not r['missing'] and len(r['cells']) == 5
    assert r['cells']['combined']['rate'] == .1
    assert r['cells']['high']['rate'] == .2
    path = tmp_path/'fast.json'
    rec = json.loads(path.read_text())
    path.rename(tmp_path/'original.json')
    rec['split'][0][1] = 'corrupt'
    base.save(path, rec)
    with pytest.raises(AssertionError):
        audit(tmp_path, ref)
