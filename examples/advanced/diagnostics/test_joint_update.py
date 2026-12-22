import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from joint_update import audit, experiment, nested, prior, settings
from run_joint_update import command, jobs, queue


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h86-joint-update-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [3, 3, 9]
    assert len({queue.run_name(j) for group in batches for j in group}) == 15
    args = command(tmp_path, tmp_path, tmp_path, batches[0][-1])
    assert '--extra=f._assessment_fold=2' in args and any(s.startswith('fedot.h86.') for s in args)


def test_settings():
    assert set(settings(1200, 10)) == {'joint'}
    for n, rate in ((6000, .15), (39117, .2), (42000, .075)):
        arms = settings(n, 10)
        assert arms['uncapped'] == dict(arms['joint'], learning_rate=rate)
        assert arms['joint'] == dict(nested.settings(n, 10)['control'], max_delta_step=1., path_smooth=20.)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_real(tmp_path):
    n = 1200
    x = pd.DataFrame(np.random.RandomState(104886).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % 10
    x['a'] += y * .5
    for name, run in [('base', nested.experiment), ('old', prior.experiment), ('joint', experiment)]:
        path = tmp_path / name
        path.mkdir()
        p, _ = run(x[:n], y[:n], x[n:], path, 1)
        assert p.shape == (60, 10)
    r = audit(path, tmp_path / 'old', tmp_path / 'base', 1)
    assert len(r['cells']) == 10 and r['cells']['uncapped_refit']['rate'] == .075
    with pytest.raises(AssertionError):
        audit(path, tmp_path / 'old', tmp_path / 'base', 2)
