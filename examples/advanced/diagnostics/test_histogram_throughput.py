import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from histogram_throughput import audit, config, experiment, order
from run_histogram_throughput import command, jobs, queue


def test_queue(tmp_path):
    base = Path(__file__).resolve().parent
    path = base/'protocol.json'
    if not path.exists():
        path = base.parents[2]/'docs/source/benchmarks/h127-histogram-throughput-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [6, 9, 3]
    assert len({queue.run_name(j) for b in batches for j in b}) == 18
    assert '--extra=f._order_fold=9' in command(tmp_path, tmp_path, tmp_path, batches[1][-1])
    assert len({order(f)[0] for f in [0, 4, 9]}) == 3


def test_params():
    reference = config(10000, 2, 'plain')
    assert all(config(10000, 2, 'columns')[key] == dict(value, feature_fraction=.9)
               for key, value in reference.items())
    assert all(config(10000, 2, 'bins')[key] == dict(value, max_bin=63)
               for key, value in reference.items())


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_real(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104927).normal(size=(600, 20)))
    p, _ = experiment(x[:540], np.arange(540) % 2, x[540:], tmp_path, 4)
    assert p.shape == (60, 2)
    result = audit(tmp_path, 4)
    assert result['fits'] == 9
    with pytest.raises(AssertionError):
        audit(tmp_path, 9)
