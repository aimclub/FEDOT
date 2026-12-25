import json
from pathlib import Path

import numpy as np
import pytest

from refresh_leaves import audit, compare_trees, experiment
from run_refresh_leaves import jobs, command, queue


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h147-refresh-leaves-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [3, 3, 9]
    assert len({queue.run_name(j) for group in batches for j in group}) == 15
    assert 'fedot.h147.medium.Fashion-MNIST.fold0.refresh' in command(
        tmp_path, tmp_path, tmp_path, batches[0][0])


def test_structure():
    a = 'Tree=0\nthreshold=1\nleaf_value=0 2\n'
    assert compare_trees(a, a.replace('0 2', '2 0'), 1, 1) == 1
    with pytest.raises(AssertionError):
        compare_trees(a, a.replace('threshold=1', 'threshold=2'), 1, 1)


@pytest.mark.skip(reason='H147 closed after native LightGBM refit crashed during synthetic preflight')
def test_old_smoke(tmp_path):
    import pandas as pd
    actual = Path(__file__).resolve().parent
    old = actual.with_name('near-full-leaves-20261225')/'preflight/smoke1'
    if not old.exists():
        pytest.skip('Retained H138 fixture required')
    x = pd.DataFrame(np.random.RandomState(104872).normal(size=(120, 4)), columns=list('abcd'))
    y = np.arange(90) % 3
    p, _ = experiment(x[:90], y, x[90:], tmp_path, old)
    assert p.shape == (30, 3)
    r = audit(tmp_path, old)
    assert r['k'] == 3 and r['changes'] > 0
