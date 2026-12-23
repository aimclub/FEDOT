import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from full_policy_transfer import audit, experiment, route
from run_full_policy_transfer import jobs, all_cases, queue, command


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h99-full-policy-transfer-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [55, 49, 54]
    assert len({queue.run_name(j) for h in queue.HOSTS for j in all_cases(plan, h)}) == 342
    assert sum(1 + (j['mode'] == 'joint') for batch in batches for j in batch) == 203
    assert '--extra=f._policy_mode=joint' in command(tmp_path, tmp_path, tmp_path, batches[0][0])


def test_route():
    assert route(50000, 10, 5000, 100) == 'joint'
    assert route(3000, 2, 1176, 90) == 'paid'
    assert route(3000, 2, 1177, 100) == 'shared'
    assert route(3000, 2, 1177, 99) == 'fixed'


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n,mode', [(2, 3000, 'fixed'), (10, 1400, 'joint')])
def test_actual(tmp_path, k, n, mode):
    import full_train_transfer as before
    x = pd.DataFrame(np.random.RandomState(104899 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    if k > 2:
        x['a'] += y * .5
    old, full = tmp_path / 'old', tmp_path / 'full'
    for folder in (old, full, tmp_path):
        folder.mkdir(exist_ok=True)
        np.save(folder / 'truth.npy', y[n:])
    before.transfer.experiment(x[:n], y[:n], x[n:], old)
    before.experiment(x[:n], y[:n], x[n:], full, old)
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, old, mode)
    assert p.shape == (60, k)
    result = audit(tmp_path, old, full, mode)
    assert ('pilot' in result['cells']) == (mode == 'joint')
    with pytest.raises(AssertionError):
        audit(tmp_path, old, full, 'shared')
