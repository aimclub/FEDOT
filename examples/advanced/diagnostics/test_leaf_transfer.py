import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from adaptive_leaf_joint import audit, experiment
from run_leaf_transfer import command, jobs, policy, queue


def test_queue(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h131-leaf-transfer-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [9, 15, 9]
    assert len({queue.run_name(j) for group in batches for j in group}) == 33
    assert 'fedot.h131.small.dilbert.fold1.transfer' in command(tmp_path, tmp_path, tmp_path, batches[0][0])
    plan['tasks'][0]['k'] = 10
    with pytest.raises(AssertionError):
        jobs(plan, 'ruthenium')


def test_validation_only():
    plain = dict(initial=dict(rounds=45, validation=.4), extra=None, rate=.1, horizon=45)
    joint = dict(plain, extra=dict(rounds=57, validation=.4))
    arms = dict(plain=plain, joint=joint)
    assert policy(arms) == 'plain'
    joint.update(extra=dict(rounds=57, validation=.38), horizon=57, rate=.075, loss=999)
    assert policy(arms) == 'joint'
    joint['rate'] = .1
    with pytest.raises(AssertionError):
        policy(arms)


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104931).normal(size=(600, 5)))
    p, _ = experiment(x[:540], np.arange(540) % 4, x[540:], tmp_path)
    assert p.shape == (60, 4)
    r = audit(tmp_path)
    assert policy(r['results']) in ('joint', 'plain') and 4 <= r['fits'] <= 6
