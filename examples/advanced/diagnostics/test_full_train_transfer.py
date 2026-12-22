import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from full_train_transfer import audit, experiment, settings, transfer
from run_full_train_transfer import command, jobs, queue


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h84-full-train-transfer-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [117, 117, 108]
    assert len({queue.run_name(j) for batch in batches for j in batch}) == 342
    assert all(j['fold'] != 3 for batch in batches for j in batch)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h84.small.Australian.fold0.alltrain' in args
    assert 'Australian.fold0.transfer' in args[-1]


def test_label_mismatch(tmp_path):
    y = np.arange(60) % 2
    np.save(tmp_path / 'train.npy', y)
    with pytest.raises(AssertionError):
        settings(y[::-1], tmp_path)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen runtime')
@pytest.mark.parametrize('k,n', [(2, 700), (5, 1800)])
def test_horizon(tmp_path, k, n):
    pilot = tmp_path / 'source'
    pilot.mkdir()
    x = pd.DataFrame(np.random.RandomState(104884 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 4 / k
    transfer.experiment(x[:n], y[:n], x[n:], pilot)
    for folder in (pilot, tmp_path):
        np.save(folder / 'truth.npy', y[n:])
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, pilot)
    assert p.shape == (60, k)
    result = audit(tmp_path, pilot)
    assert len(result['cells']) == (2 if k == 2 else 1)
    assert result['split'][0][0] == n
    assert all(c['budget'] == json.loads((pilot / f'{arm}.json').read_text())['rounds']
               for arm, c in result['cells'].items())
    (tmp_path / 'combined.json').rename(tmp_path / 'original.json')
    invalid = json.loads((tmp_path / 'original.json').read_text())
    invalid['params']['n_estimators'] += 1
    (tmp_path / 'combined.json').write_text(json.dumps(invalid))
    with pytest.raises(AssertionError):
        audit(tmp_path, pilot)
