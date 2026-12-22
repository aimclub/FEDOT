import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from nested_stability import audit, experiment, nested, settings
from run_nested_stability import command, jobs, queue


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h80-nested-stability-plan.json'
    plan = json.loads(path.read_text())
    groups = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, groups)) == [12, 18, 18]
    assert len({queue.run_name(j) for group in groups for j in group}) == 48
    args = command(tmp_path, tmp_path, tmp_path, groups[0][0])
    assert '--extra=f._assessment_fold=0' in args and any(s.startswith('fedot.h80.') for s in args)
    for n, k, rate in [(700, 10, .075), (6000, 10, .1), (6000, 7, .15), (30000, 3, .2)]:
        for name, cfg in settings(n, k).items():
            assert cfg['learning_rate'] == rate and plan['settings'][name].items() <= cfg.items()


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(3, 9000), (10, 3000)])
def test_real(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104880 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 4 / k
    ref = tmp_path / 'reference'
    ref.mkdir()
    nested.experiment(x[:n], y[:n], x[n:], ref, 1)
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, 1)
    assert p.shape == (60, k)
    result = audit(tmp_path, ref, 1)
    assert len(result['cells']) == 6 and result['k'] == k
    for name in ('bounded', 'smooth', 'baseline'):
        assert result['cells'][name]['rounds'] == result['cells'][name + '_refit']['budget']
    with pytest.raises(AssertionError):
        audit(tmp_path, ref, 0)
