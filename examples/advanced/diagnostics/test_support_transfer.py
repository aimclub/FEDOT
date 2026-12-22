import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from support_transfer import audit, experiment, partition, settings, skip_pilot
from run_support_transfer import command, jobs, queue


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h90-support-transfer-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [117, 117, 108]
    assert len({queue.run_name(j) for group in batches for j in group}) == 342
    assert all(j['fold'] != 3 for batch in batches for j in batch)
    assert 'fedot.h90.small.Australian.fold0.support' in command(tmp_path, tmp_path, tmp_path, batches[0][0])


def test_support():
    assert json.dumps(skip_pilot(np.array([1000, 1000]))) == 'true'
    assert json.dumps(skip_pilot(np.array([1000, 999]))) == 'false'
    assert not skip_pilot([999, 30000]) and skip_pilot([1000, 1000, 1000])
    assert not skip_pilot([30000, 50, 3000])
    train, assess = partition(np.arange(2500) % 2, 0)
    assert len(train) == 2000 and len(assess) == 500 and not set(train).intersection(assess)
    assert set(settings(6000, 10)) == {'control', 'smooth'}
    assert set(settings(6000, 9)) == {'control', 'adaptive'}


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 2600), (10, 1800), (3, 900)])
def test_fit(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104890 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    if k > 2:
        x['a'] += y * 4 / k
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path)
    assert p.shape == (60, k)
    result = audit(tmp_path)
    assert result['skip'] == (k == 2)
    assert ('fixed' in result['cells']) == (k == 2)
    assert ('smooth' in result['cells']) == (k == 10)
    path = tmp_path / 'decision.json'
    rec = json.loads(path.read_text())
    path.rename(tmp_path / 'original.json')
    path.write_text(json.dumps(dict(rec, skip=not rec['skip'])))
    with pytest.raises(AssertionError):
        audit(tmp_path)
