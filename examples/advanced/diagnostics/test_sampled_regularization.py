import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from sampled_regularization import audit, config, experiment, FOLDS, order, split
from run_sampled_regularization import command, jobs, queue


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h143-sampled-regularization-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [6, 6, 18]
    assert len({queue.run_name(j) for group in batches for j in group}) == 30
    assert 'fedot.h143.medium.Fashion-MNIST.fold0.regularized' in command(
        tmp_path, tmp_path, tmp_path, batches[0][0])
    assert [order(f)[0] for f in FOLDS] == ['plain', 'joint', 'sampled']*2


def test_config():
    for width in (27, 784):
        plain, joint, sampled = [config(55000, 100, a, width)['control'] for a in order(0)]
        assert sampled == dict(joint, bagging_fraction=.3)
        assert sampled['fit_time_limit'] == plain['fit_time_limit'] == 81.
        assert ('max_bin' in sampled) == (width == 784)
        assert sampled['path_smooth'] == 20. and sampled['max_delta_step'] == 1.
    train, assess = split(np.arange(10000) % 10)
    assert len(train) == 9500 and len(assess) == 500 and not np.intersect1d(train, assess).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104943).normal(size=(1500, 260)))
    p, _ = experiment(x[:1400], np.arange(1400) % 10, x[1400:], tmp_path, 1)
    assert p.shape == (100, 10)
    r = audit(tmp_path, 1)
    assert r['width'] == 260 and len(r['results']) == 3 and r['assess'] == 70
    with pytest.raises(AssertionError):
        audit(tmp_path, 2)
