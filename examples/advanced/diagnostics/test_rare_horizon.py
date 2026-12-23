import json
from pathlib import Path
import sys

import numpy as np
import pytest

from run_rare_horizon import command, diagnostics, jobs, queue, verify_split
from summarize_rare_horizon import passed


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h101-rare-horizon-plan.json'
    plan = json.loads(path.read_text())
    batch = jobs(plan, 'ruthenium')
    assert len({queue.run_name(j) for j in batch}) == 18
    args = command(tmp_path, tmp_path, tmp_path, batch[-1])
    assert 'fedot.h101.medium.KDDCup09_appetency.fold9.rare' in args
    assert 'KDDCup09_appetency.fold9.support' in args[-1]
    with pytest.raises(AssertionError):
        jobs(plan, 'copper')


def test_split(tmp_path):
    other = tmp_path / 'alt'
    other.mkdir()
    y = (np.arange(100) % 25 == 0).astype(int)
    np.savez(tmp_path / 'partition.npz', y=y, train=np.arange(80), assess=np.arange(80, 100))
    np.savez(other / 'partition.npz', y=y, assess=np.arange(20))
    with pytest.raises(AssertionError):
        verify_split(tmp_path, other)
    np.savez(tmp_path / 'partition.npz', y=y, train=np.arange(81), assess=np.arange(81, 100))
    assert verify_split(tmp_path, other) == 1
    with pytest.raises(AssertionError):
        verify_split(tmp_path, tmp_path)


def test_diagnostics():
    y = np.array([0, 1, 1, 1])
    p = np.array([[.7, .3], [.2, .8], [.1, .9], [.3, .7]])
    loss = -np.log([.7, .8, .9, .7]).mean()
    r = diagnostics(y, p, 0, loss)
    assert r['rare_count'] == 1 and r['auc'] == r['ap'] == 1
    assert r['rare_loss'] == pytest.approx(-np.log(.7))
    with pytest.raises(AssertionError):
        diagnostics(y, p, 0, loss + .01)


def test_gate():
    r = dict(pairs=18, n=2, wins=2, value=.99)
    assert passed(r)
    assert not any(passed(dict(r, **v)) for v in [dict(wins=1), dict(pairs=17), dict(value=.99001)])


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_real_rare(tmp_path):
    import pandas as pd
    from matched_horizon import audit, experiment, support
    n = 2400
    x = pd.DataFrame(np.random.RandomState(104901).normal(size=(n + 60, 6)), columns=list('abcdef'))
    y = (np.arange(n + 60) % 30 == 0).astype(int)
    x['a'] += y * 1.6
    source = tmp_path / 'pilot'
    source.mkdir()
    support.experiment(x[:n], y[:n], x[n:], source)
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, source)
    assert p.shape == (60, 2)
    result = audit(tmp_path, source)
    assert result['cells']['matched']['budget'] == result['cells']['control']['rounds']
    assert result['shared'] != (tmp_path / 'matched.npz').exists()
