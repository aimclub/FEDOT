import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from one_pass import audit, experiment, nested, new_models
from run_one_pass import command, jobs, queue


def test_plan(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h82-one-pass-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    items = [j for batch in batches for j in batch]
    assert len({queue.run_name(j) for j in items}) == 114
    assert all(new_models(j['horizons']) for j in items)
    assert sum(len(new_models(j['horizons'])) for j in items) == 201
    args = command(tmp_path, tmp_path, tmp_path, items[0])
    assert '--extra=f._assessment_fold=0' in args and any(s.startswith('fedot.h82.') for s in args)


def test_no_repeat():
    assert new_models(dict(paid=100, fixed=100, transfer=80)) == {80: 'transfer'}
    assert new_models(dict(paid=80, fixed=100, transfer=80)) == {100: 'fixed'}
    assert new_models(dict(paid=80, fixed=100, transfer=100)) == {100: 'fixed'}
    with pytest.raises(AssertionError):
        new_models(dict(paid=80, fixed=100, transfer=101))


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 900), (10, 3000)])
def test_real(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104882 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 4 / k
    ref = tmp_path / 'reference'
    ref.mkdir()
    nested.experiment(x[:n], y[:n], x[n:], ref, 1)
    paid = json.loads((ref / 'control.json').read_text())['rounds']
    horizons = dict(paid=paid, fixed=100, transfer=paid if paid < 100 and k == 2 else 57)
    p, _ = experiment(x[:n], y[:n], x[n:], tmp_path, 1, horizons)
    assert p.shape == (60, k)
    res = audit(tmp_path, ref, 1, horizons)
    assert res['fits'] == len(new_models(horizons))
    for arm in ('fixed', 'transfer'):
        assert res['cells'][arm]['budget'] == horizons[arm]
    with pytest.raises(AssertionError):
        audit(tmp_path, ref, 1, dict(horizons, paid=paid + 1))
