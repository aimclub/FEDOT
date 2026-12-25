import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from gradient_sampling import audit, params, partition, experiment
from run_gradient_sampling import jobs, command


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h136-gradient-sampling-plan.json'
    plan = json.loads(path.read_text())
    batch = [j for h in plan['hosts'] for j in jobs(plan, h)]
    assert len({(j['fold'], j['side']) for j in batch}) == len(batch) == 30
    assert '--extra=f._sampling_arm=goss' in command(tmp_path, tmp_path, tmp_path, batch[1])
    assert params('uniform')['bagging_fraction'] == .3
    assert params('goss')['bagging_freq'] == 0


def test_partition():
    train, assess = partition(np.arange(10000) % 10)
    assert len(train) == 9500 and len(assess) == 500 and not np.intersect1d(train, assess).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104936).normal(size=(1400, 5)), columns=list('abcde'))
    y = np.arange(1200) % 3
    x.loc[:1199, 'a'] += y
    rows = []
    for arm in ['support', 'uniform', 'goss']:
        folder = tmp_path/arm
        folder.mkdir()
        p, _ = experiment(x[:1200], y, x[1200:], folder, arm)
        assert p.shape == (200, 3)
        rows.append(audit(folder, arm))
    assert rows[0]['split'] == rows[1]['split'] == rows[2]['split']
    assert .8 <= rows[0]['fraction'] <= .9
    assert all(r['rounds'] > 10 and .2 < r['fraction'] < .45 for r in rows[1:])
