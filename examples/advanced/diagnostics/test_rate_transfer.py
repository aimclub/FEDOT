import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from rate_transfer import arms, audit, experiment, rate
from run_rate_transfer import BoundedQueue, command, jobs, queue


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h73-rate-transfer-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [117, 117, 108]
    assert len({(j['task'], j['fold']) for b in batches for j in b}) == 342
    assert all(j['fold'] != 3 for b in batches for j in b)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h73.small.Australian.fold0.transfer' in args and '--extra=seed=104732' in args
    mapping = dict(slow=.075, combined=.1, fast=.15, high=.2)
    for n in (1, 1000, 1001, 5000, 5001, 10000, 20000, 20001, 40960, 40961, 49152, 49153,
              50000, 50001, 65536, 65537, 100000, 100001, 300001):
        leaves = arms(n)['combined']['num_leaves']
        fields = dict(rows=n, density=n / leaves)
        choice = next((a for k, lo, hi, a in plan['policy']['rules'] if lo < fields[k] <= hi),
                      plan['policy']['default'])
        assert mapping[choice] == rate(n, leaves)
        assert ('frozen' in arms(n)) == (choice != 'combined')


def test_deadline():
    with patch('time.strftime', return_value='2026-12-23T08:55:00Z'), pytest.raises(TimeoutError):
        list(BoundedQueue([1]))


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 500), (5, 1500), (3, 6000)])
def test_observed(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104873 + k).normal(size=(n + 60, 5)), columns=list('abcde'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 1.5
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path)
    assert p.shape == (60, k)
    internal = audit(tmp_path)
    assert internal['outer'] == {} and set(internal['cells']) == set(arms(n))
    if n == 6000:
        assert internal['cells']['decay']['last'] == .05
    np.save(tmp_path / 'truth.npy', y[n:])
    out = audit(tmp_path, outer=True)
    assert out['cells'] == internal['cells'] and 'decay' not in out['outer']
    path = tmp_path / 'decay-rates.json'
    trace = json.loads(path.read_text())
    path.rename(tmp_path / 'original-rates.json')
    trace[0] = .05
    path.write_text(json.dumps(trace))
    with pytest.raises(AssertionError):
        audit(tmp_path)
