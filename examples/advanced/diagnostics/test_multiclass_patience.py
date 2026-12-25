import json
from pathlib import Path
import sys

import numpy as np
import pytest

from multiclass_patience import audit, config, experiment, FOLDS, order, split
from run_multiclass_patience import jobs, summarize


def test_plan():
    root = Path(__file__).resolve().parent
    path = root/'protocol.json'
    if not path.exists():
        path = root.parents[2]/'docs/source/benchmarks/h153-multiclass-patience-plan.json'
    assert [j['fold'] for j in jobs(json.loads(path.read_text()), 'dysprosium')] == FOLDS
    assert sum(order(f)[0] == 'short' for f in FOLDS) == 3
    assert config(55000, 100, 'short')['control'] == dict(config(55000, 100, 'plain')['control'],
                                                         early_stopping_rounds=10)
    train, assess = split(np.arange(10000) % 100)
    assert len(assess) == 500 and np.intersect1d(train, assess).size == 0


def test_gate():
    r = dict(status='valid', results=dict(plain=dict(fit=1, initial=dict(budget=80)),
                                          short=dict(fit=.9, initial=dict(budget=60))),
             equal=dict(initial=True, refit=True), prefix=True, regular=True)
    assert summarize([r]*6)['passed']
    assert not summarize([r]*5+[dict(r, prefix=False)])['passed']
    assert not summarize([r]*5)['passed']


@pytest.mark.skipif(sys.platform == 'win32', reason='Frozen host runtime')
def test_real(tmp_path):
    import pandas as pd
    x = pd.DataFrame(np.random.RandomState(104954).normal(size=(1500, 9)))
    p, _ = experiment(x[:1400], np.arange(1400) % 10, x[1400:], tmp_path, 1)
    assert p.shape == (100, 10)
    r = audit(tmp_path, 1)
    assert r['fits'] == 4 and r['prefix']
