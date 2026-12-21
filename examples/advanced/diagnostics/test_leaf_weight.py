import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

from leaf_weight import audit, experiment, weights


def test_jobs(tmp_path):
    from run_leaf_weight import command, jobs, queue
    plan = json.loads(plan_path().read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [1, 2, 2]
    assert len({j['task'] for b in batches for j in b}) == 5
    assert all(j['fold'] == 3 and j['seed'] == 104732 for b in batches for j in b)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h66.small.vehicle.fold3.weight' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']


def plan_path():
    here = Path(__file__).resolve().parent
    return here/'protocol.json' if (here/'protocol.json').exists() else (
        here.parents[2]/'docs/source/benchmarks/h66-leaf-weight-plan.json')


def test_mass_bound():
    text = ('[min_sum_hessian_in_leaf: 1]\nnum_leaves=2\nleaf_weight=1.1 1.8\n'
            'num_leaves=1\nleaf_weight=0\nnum_leaves=2\nleaf_weight=1.1 2.5\n')
    lengths, info = weights(text)
    assert lengths == [2, 1, 2] and info['insufficient_mass'] == 1 and info['shallow'] == 2
    assert weights(text.replace(': 1]', ': 0.1]'))[1]['insufficient_mass'] == 0


def test_eligibility(tmp_path):
    for n, k in [(100, 2), (5001, 4)]:
        with pytest.raises(AssertionError):
            experiment(None, np.arange(n) % k, None, tmp_path)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_paired_fit(tmp_path):
    from leaf_schedule import fit_arm
    x = pd.DataFrame(np.random.RandomState(104867).normal(size=(450, 8)), columns=list('abcdefgh'))
    x['i'] = pd.Categorical(np.arange(450) % 7)
    y = np.arange(450) % 5
    x['a'] += y
    control = tmp_path/'control'
    control.mkdir()
    np.save(control/'train.npy', y[:400])
    np.save(control/'truth.npy', y[400:])
    fit_arm('native', x.iloc[:400], y[:400], x.iloc[400:], control, time.monotonic()+120)
    experiment(x.iloc[:400], y[:400], x.iloc[400:], tmp_path)
    np.save(tmp_path/'truth.npy', y[400:])
    record = audit(tmp_path, control)
    assert record['models']['candidate']['threshold'] == .1 and record['matched_rounds'] >= 1
    (tmp_path/'truth.npy').rename(tmp_path/'original.npy')
    np.save(tmp_path/'truth.npy', y[400:][::-1])
    with pytest.raises(AssertionError):
        audit(tmp_path, control)
