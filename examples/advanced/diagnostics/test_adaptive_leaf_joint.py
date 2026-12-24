import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from adaptive_leaf_joint import audit, choose, config, experiment, split
from run_adaptive_leaf_joint import command, jobs, Limited, queue


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    file = base/'protocol.json'
    if not file.exists():
        file = base.parents[2]/'docs/source/benchmarks/h117-adaptive-leaf-joint-plan.json'
    plan = json.loads(file.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [9, 9, 27]
    assert len({queue.run_name(j) for group in batches for j in group}) == 45
    assert 'fedot.h117.medium.Fashion-MNIST.fold0.adaptive' in command(
        tmp_path, tmp_path, tmp_path, batches[0][0])
    with patch('time.strftime', return_value=plan['cutoff']), pytest.raises(TimeoutError):
        list(Limited(batches[0]))


def test_selection():
    plain = config(46940, 100, False)
    joint = config(46940, 100, True)
    assert all(p['fit_time_limit'] == 81. for p in plain.values())
    for name in plain:
        assert joint[name] == dict(plain[name], path_smooth=20., max_delta_step=1.)
    first, alt = joint['control'], joint['adaptive']
    assert alt['learning_rate'] == .075
    assert choose(first, alt, lambda p: (99, .5)) == (first, 99)
    assert choose(first, alt, lambda p: (80, p['learning_rate'])) == (alt, 80)
    calls = []
    assert choose(first, alt, lambda p: calls.append(p) or (100, .1)) == (first, 100)
    assert calls == [first]
    train, assess = split(np.arange(1000) % 10)
    assert len(train) == 800 and len(assess) == 200 and not np.intersect1d(train, assess).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Frozen host runtime required')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104917).normal(size=(800, 4)), columns=list('abcd'))
    y = np.arange(800) % 10
    x['e'] = pd.Categorical(np.arange(800) % 7)
    pred, _ = experiment(x[:750], y[:750], x[750:], tmp_path)
    assert pred.shape == (50, 10)
    row = audit(tmp_path)
    assert row['fits'] == 6 and row['k'] == 10
    file = tmp_path/'joint-choice.json'
    file.rename(tmp_path/'preserved.json')
    file.write_text('[0.2, 1]')
    with pytest.raises(AssertionError):
        audit(tmp_path)
