import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from run_wide_histograms import command, jobs, queue
from wide_histograms import audit, base, experiment, FOLDS, order, settings, split


def test_plan(tmp_path):
    base_dir = Path(__file__).resolve().parent
    path = base_dir/'protocol.json'
    if not path.exists():
        path = base_dir.parents[2]/'docs/source/benchmarks/h134-wide-histograms-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [12, 16, 4]
    assert len({queue.run_name(j) for group in batches for j in group}) == 32
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h134.medium.Fashion-MNIST.fold1.wide' in args and '--extra=f._order_fold=1' in args
    for k in [2, 9, 10]:
        arms = [order(f, k)[0] for f in FOLDS]
        assert len(set(arms)) == (4 if k == 10 else 2)


def test_settings():
    original = base.OPTIONS
    with settings(10):
        params = base.config(45000, 10, 'plain')
        both = base.config(45000, 10, 'both')
        assert all(both[key] == dict(value, max_bin=63, max_delta_step=1., path_smooth=20.)
                   for key, value in params.items())
    assert base.OPTIONS is original
    y = np.arange(600) % 10
    assert not np.intersect1d(split(y)[1], base.split(y)[1]).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104934).normal(size=(600, 260)))
    p, _ = experiment(x[:540], np.arange(540) % 10, x[540:], tmp_path, 6)
    assert p.shape == (60, 10)
    r = audit(tmp_path, 6)
    assert r['width'] == 260 and len(r['results']) == 4
    with pytest.raises(AssertionError):
        audit(tmp_path, 1)
