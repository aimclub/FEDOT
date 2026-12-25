import json
from pathlib import Path
import sys

import numpy as np
import pytest

from terminal_pair import audit, experiment, FOLDS, order, split
from run_terminal_pair import jobs, summarize


def test_plan():
    root = Path(__file__).resolve().parent
    path = root/'protocol.json'
    if not path.exists():
        path = root.parents[2]/'docs/source/benchmarks/h154-terminal-pair-plan.json'
    assert [j['fold'] for j in jobs(json.loads(path.read_text()), 'dysprosium')] == FOLDS
    assert sum(order(f)[0] == 'omit' for f in FOLDS) == 3
    train, assess = split(np.arange(10000) % 100)
    assert len(assess) == 500 and np.intersect1d(train, assess).size == 0


def test_gate():
    r = dict(status='valid', results=dict(plain=dict(fit=1), omit=dict(fit=.8)),
             equal=dict(initial=True, refit=True), regular=True, normal_output_seconds=dict(initial=.1, refit=.1))
    assert summarize([r]*6)['passed']
    assert not summarize([r]*5+[dict(r, equal=dict(initial=True, refit=False))])['passed']
    assert not summarize([r]*5)['passed']


@pytest.mark.skipif(sys.platform == 'win32', reason='Frozen host runtime')
def test_real(tmp_path):
    import pandas as pd
    x = pd.DataFrame(np.random.RandomState(104956).normal(size=(1560, 7)))
    p, _ = experiment(x[:1460], np.arange(1460) % 10, x[1460:], tmp_path, 1)
    assert p.shape == (100, 10)
    r = audit(tmp_path, 1)
    assert r['fits'] == 4 and all(r['equal'].values())
    path = tmp_path/'omit_refit-trace.json'
    changed = json.loads(path.read_text())
    changed['native_rows'] = [r['n']]
    path.write_text(json.dumps(changed))
    with pytest.raises(AssertionError):
        audit(tmp_path, 1)
