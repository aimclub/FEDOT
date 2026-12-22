import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from matched_horizon import audit, experiment, settings, support
from run_matched_horizon import jobs, queue, command


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h93-matched-horizon-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [9, 9, 27]
    assert len({queue.run_name(j) for group in batches for j in group}) == 45
    args = command(tmp_path, tmp_path, tmp_path, batches[1][-1])
    assert 'fedot.h93.medium.Volkert.fold9.matched' in args
    assert 'Volkert.fold9.support' in args[-1]


def test_constant():
    for n in (900, 6000, 42000):
        expected = support.settings(n, 10)['smooth']
        assert settings(n, 10)['joint'] == dict(expected, max_delta_step=1.)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_real(tmp_path):
    n = 1400
    x = pd.DataFrame(np.random.RandomState(104893).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % 10
    x['a'] += y * .5
    source = tmp_path / 'pilot'
    source.mkdir()
    support.experiment(x[:n], y[:n], x[n:], source)
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, source)
    assert p.shape == (60, 10)
    r = audit(tmp_path, source)
    cells = r['cells']
    assert cells['matched']['budget'] == cells['control']['rounds']
    assert r['shared'] == (cells['joint']['rounds'] == cells['control']['rounds'])
    assert r['shared'] != (tmp_path / 'matched.npz').exists()
    with pytest.raises(AssertionError):
        experiment(x[:n], y[:n][::-1], x[n:], tmp_path, source)
