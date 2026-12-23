import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from policy_first import audit, experiment, order, routes, split, prior
from run_policy_first import jobs, queue, command


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h96-policy-first-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [117, 117, 108]
    assert len({queue.run_name(j) for group in batches for j in group}) == 342
    assert 'fedot.h96.small.Australian.fold0.first' in command(tmp_path, tmp_path, tmp_path, batches[0][0])


def test_routing():
    assert order(routes([1177, 1177])) == ['fixed', 'control']
    assert order(routes([1176, 1177])) == ['control']
    assert order(routes([50, 950])) == ['control']
    assert order(routes([49, 951])) == ['control', 'joint']
    assert order(routes([2000] * 10)) == ['joint', 'control', 'fixed']
    y = np.arange(302) % 4
    assert not np.intersect1d(split(y)[1], prior.partition(y, 0)[1]).size


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 3000), (2, 1500), (10, 1400)])
def test_fit(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104896 + n).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    if n == 1500:
        y[:n] = np.arange(n) % 30 == 0
    x['a'] += y * 4 / k
    source = tmp_path / 'old'
    source.mkdir()
    np.savez(source / 'partition.npz', y=y[:n], assess=prior.partition(y[:n], 0)[1])
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path)
    assert p.shape == (60, k)
    result = audit(tmp_path, source)
    assert result['decision']['high'] == (k == 10)
    assert result['decision']['rare'] == (n == 1500)
    assert result['decision']['skip'] == (n == 3000)
    path = tmp_path / 'decision.json'
    rec = json.loads(path.read_text())
    path.rename(tmp_path / 'original.json')
    path.write_text(json.dumps(dict(rec, skip=not rec['skip'])))
    with pytest.raises(AssertionError):
        audit(tmp_path, source)
