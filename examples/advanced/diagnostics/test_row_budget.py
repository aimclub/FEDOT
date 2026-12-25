import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from row_budget import audit, config, experiment, FOLDS, order
from run_row_budget import command, jobs, queue


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h141-row-budget-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [6, 12, 6]
    assert len({queue.run_name(j) for group in batches for j in group}) == 24
    assert 'fedot.h141.large.Albert.fold0.rowbudget' in command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert [order(f)[0] for f in FOLDS] == ['plain', 'uniform', 'scaled']*2


def test_ratio():
    for n, leaves, reduced in [(110000, 128, 32), (360000, 244, 128), (490000, 244, 128)]:
        a, b, c = [config(n, 2, arm) for arm in order(0)]
        for key in a:
            assert a[key]['num_leaves'] == leaves
            assert b[key] == dict(a[key], bagging_fraction=.3)
            assert c[key] == dict(b[key], num_leaves=reduced)


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104941).normal(size=(6000, 5)))
    p, _ = experiment(x[:5800], np.arange(5800) % 2, x[5800:], tmp_path, 1)
    assert p.shape == (200, 2)
    r = audit(tmp_path, 1)
    assert r['results']['scaled']['leaves'] == 16 and r['results']['plain']['leaves'] == 32
    with pytest.raises(AssertionError):
        audit(tmp_path, 2)
