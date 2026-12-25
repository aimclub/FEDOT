import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from deterministic_output import ARMS, audit, experiment, params, partition
from run_deterministic_output import jobs, command, summarize


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h144-deterministic-output-plan.json'
    batch = jobs(json.loads(path.read_text()), 'copper')
    assert len({(j['fold'], j['side']) for j in batch}) == len(batch) == 60
    assert '--extra=f._det_arm=auto' in command(tmp_path, tmp_path, tmp_path, batch[0])
    assert summarize([]) == dict(complete=False)


def test_settings():
    train, assess = partition(np.arange(10000) % 10)
    assert len(train) == 9500 and len(assess) == 500 and not np.intersect1d(train, assess).size
    assert params('fixed') == params('omit') == dict(params('auto'), deterministic=True, force_col_wise=True)
    assert params('auto') == params('auto_omit') and params('support')['bagging_fraction'] == .85


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104944).normal(size=(1400, 5)), columns=list('abcde'))
    y = np.arange(1200) % 3
    x.loc[:1199, 'a'] += y
    rows = {}
    for arm in ARMS:
        folder = tmp_path/arm
        folder.mkdir()
        p, _ = experiment(x[:1200], y, x[1200:], folder, arm)
        assert p.shape == (200, 3)
        rows[arm] = audit(folder, arm)
        assert rows[arm]['stable']
    assert rows['fixed']['hashes'] == rows['omit']['hashes']
    assert rows['fixed']['native_rows'] == [1140] and rows['omit']['native_rows'] == []
    with pytest.raises(AssertionError):
        audit(tmp_path/'fixed', 'auto')
