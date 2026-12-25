import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from near_full_leaves import audit, config, experiment, FOLDS, order, split
from run_near_full_leaves import command, jobs, queue


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h138-near-full-leaves-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [9, 9, 27]
    assert len({queue.run_name(j) for group in batches for j in group}) == 45
    assert 'fedot.h138.medium.Fashion-MNIST.fold0.nearfull' in command(
        tmp_path, tmp_path, tmp_path, batches[0][0])
    assert sum(order(f)[0] == 'joint' for f in FOLDS) == 4


def test_boundaries():
    for width in [255, 256]:
        a = config(55742, 100, 'plain', width)
        b = config(55742, 100, 'joint', width)
        assert a['control']['fit_time_limit'] == b['control']['fit_time_limit'] == 81.
        assert 'max_bin' not in a['control']
        assert b['control'].get('max_bin', 255) == (63 if width == 256 else 255)
        assert b['control']['path_smooth'] == 20. and b['control']['max_delta_step'] == 1.
    y = np.arange(10000) % 10
    train, assess = split(y)
    assert len(train) == 9500 and len(assess) == 500 and not np.intersect1d(train, assess).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104938).normal(size=(600, 260)))
    p, _ = experiment(x[:540], np.arange(540) % 10, x[540:], tmp_path, 1)
    assert p.shape == (60, 10)
    r = audit(tmp_path, 1)
    assert r['width'] == 260 and r['assess'] == 27 and 4 <= r['fits'] <= 6
    with pytest.raises(AssertionError):
        audit(tmp_path, 0)
