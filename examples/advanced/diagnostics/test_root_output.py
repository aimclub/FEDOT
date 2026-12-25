import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from root_output import ARMS, audit, check_scope, experiment, params
from run_root_output import jobs, command, summarize


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h139-root-output-plan.json'
    batch = jobs(json.loads(path.read_text()), 'ruthenium')
    assert len({(j['fold'], j['side']) for j in batch}) == len(batch) == 40
    assert '--extra=f._root_arm=omit' in command(tmp_path, tmp_path, tmp_path, batch[1])
    assert params('fixed') == params('omit') and params('omit')['n_estimators'] == 20
    assert params('fast')['n_estimators'] == params('support')['n_estimators'] == 100
    assert summarize([]) == dict(complete=False)


def test_scope():
    root = SimpleNamespace(operation=SimpleNamespace(operation_type='lgbm'), fitted_operation=None)
    pipe = SimpleNamespace(nodes=[root], root_node=root)
    check_scope(pipe, {})
    for forbidden in [dict(fold_id=0), dict(predictions_cache=object())]:
        with pytest.raises(ValueError):
            check_scope(pipe, forbidden)
    pipe.nodes.append(None)
    with pytest.raises(ValueError):
        check_scope(pipe, {})


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104939).normal(size=(1400, 5)), columns=list('abcde'))
    y = np.arange(1200) % 3
    x.loc[:1199, 'a'] += y
    rows = []
    predictions = []
    for arm in ARMS:
        folder = tmp_path/arm
        folder.mkdir()
        p, _ = experiment(x[:1200], y, x[1200:], folder, arm)
        assert p.shape == (200, 3)
        predictions.append(p)
        rows.append(audit(folder, arm))
    assert rows[0]['hashes'] == rows[1]['hashes']
    assert np.array_equal(predictions[0], predictions[1])
    assert rows[0]['native_rows'] == [1140] and rows[1]['native_rows'] == []
