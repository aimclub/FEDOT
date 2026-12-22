import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from nested_refit import audit, config, experiment, partition, settings
from run_nested_refit import command, jobs, queue


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h78-nested-refit-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [39, 39, 36]
    assert len({queue.run_name(j) for group in batches for j in group}) == 114
    args = command(tmp_path, tmp_path, tmp_path, batches[0][-1])
    assert '--extra=f._assessment_fold=2' in args


def test_folds_and_policy():
    y = np.arange(302) % 4
    rows = np.concatenate([partition(y, fold)[1] for fold in range(3)])
    assert np.array_equal(np.sort(rows), np.arange(len(y)))
    assert settings(9000, 10).keys() == settings(4000, 3).keys() == {'control'}
    assert settings(9000, 9)['adaptive']['learning_rate'] == .15
    assert settings(800, 10)['adaptive']['learning_rate'] == .075
    with pytest.raises(AssertionError):
        config({}, 101)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 600), (10, 3000), (3, 9000)])
def test_refit(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104878 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 4 / k
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, 1)
    assert p.shape == (60, k)
    record = audit(tmp_path, 1)
    assert record['splits']['_refit'][0][0] == 2 * n // 3
    assert len(record['cells']) == (2 if k == 10 else 4)
    assert record['cells']['control_refit']['budget'] == record['cells']['control']['rounds']
    with pytest.raises(AssertionError):
        audit(tmp_path, 2)
