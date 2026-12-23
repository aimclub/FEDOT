import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from run_plain_horizon import command, jobs, queue
from plain_horizon import audit, experiment, horizon, nested, support


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h109-plain-horizon-plan.json'
    plan = json.loads(path.read_text())
    batch = jobs(plan, 'ruthenium')
    assert len({queue.run_name(j) for j in batch}) == 18
    args = command(tmp_path, tmp_path, tmp_path, batch[0])
    assert 'fedot.h109.medium.APSFailure.fold0.long' in args
    assert 'APSFailure.fold0.rare' in args[-1]
    with pytest.raises(AssertionError):
        jobs(plan, 'dysprosium')


def write_reference(path, old, new):
    cfg = dict(learning_rate=.1, max_delta_step=1., path_smooth=20.)
    (path / 'matched.json').write_text(json.dumps(dict(params=dict(n_estimators=old))))
    (path / 'joint.json').write_text(json.dumps(dict(params=cfg, seed=104732, rounds=new)))


def test_no_repeat(tmp_path):
    write_reference(tmp_path, 15, 16)
    assert horizon(tmp_path) == 16
    for new in (14, 15, 101):
        write_reference(tmp_path, 15, new)
        with pytest.raises(AssertionError):
            horizon(tmp_path)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_real(tmp_path):
    import pandas as pd
    import time
    n = 1800
    x = pd.DataFrame(np.random.RandomState(104909).normal(size=(n + 60, 6)), columns=list('abcdef'))
    y = (np.arange(n) % 25 == 0).astype(int)
    source = tmp_path / 'reference'
    source.mkdir()
    write_reference(source, 15, 31)
    train, assess = support.partition(y, 0)
    np.savez(source / 'partition.npz', y=y, train=train, assess=assess)
    cfg = dict(support.settings(len(train), 2)['control'], max_delta_step=1., path_smooth=20.)
    with patch.object(nested, 'inspect_model', support.leaf.inspect):
        nested.fit(x[:n], y, train, assess, 'joint_refit', nested.config(cfg, 31), source, time.monotonic() + 324)
    p, _ = experiment(x[:n], y, x[n:], tmp_path, source)
    assert p.shape == (60, 2)
    result, labels, pred, counts = audit(tmp_path, source)
    assert result['budget'] == 31 and len(labels) == len(pred) == 360 and sum(counts) == 1440
    np.savez(tmp_path / 'plain_long.npz', idx=assess[::-1], p=pred)
    with pytest.raises(AssertionError):
        audit(tmp_path, source)
