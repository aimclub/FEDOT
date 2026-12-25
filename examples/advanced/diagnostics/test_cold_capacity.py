import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from cold_capacity import partition, leaves, experiment, audit
from run_cold_capacity import jobs, command, summarize


def test_plan(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h129-cold-capacity-plan.json'
    batch = jobs(json.loads(path.read_text()), 'copper')
    assert len(batch) == 40
    assert len({(j['fold'], j['side']) for j in batch}) == 40
    assert '--extra=f._capacity_arm=integrated' in command(tmp_path, tmp_path, tmp_path, batch[1])
    assert leaves(355840, 355) == 34
    assert summarize([]) == dict(complete=False)


def test_partition():
    train, assess = partition(np.arange(10000) % 10)
    assert len(train) == 9500 and len(assess) == 500
    assert not np.intersect1d(train, assess).size


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_four_methods(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104929).normal(size=(600, 5)), columns=list('abcde'))
    y = np.arange(540) % 3
    rows = []
    for name in ['native', 'integrated', 'support', 'direct']:
        folder = tmp_path/name
        folder.mkdir()
        p, _ = experiment(x[:540], y, x[540:], folder, name)
        assert p.shape == (60, 3)
        rows.append(audit(folder, name))
    assert rows[0]['splits']['pilot'] == rows[1]['splits']['pilot'] == rows[2]['splits']['pilot']
    assert rows[1]['splits']['full'] == rows[3]['splits']['full']
