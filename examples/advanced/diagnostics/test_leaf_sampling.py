import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

from leaf_sampling import arms, audit, base, calibrate, experiment, inspect_sample, scale
from run_leaf_sampling import jobs, command, queue


def test_coverage(tmp_path):
    here = Path(__file__).resolve().parent
    plan = here/'protocol.json'
    if not plan.exists():
        plan = here.parents[2]/'docs/source/benchmarks/h68-leaf-sampling-plan.json'
    plan = json.loads(plan.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [13, 13, 12]
    assert len({j['task'] for batch in batches for j in batch}) == 38
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert 'fedot.h68.small.Australian.fold3.sampled' in args
    assert '--extra=seed=104732' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']
    for n in [5000, 5001, 20000, 20001, 50001, 300001]:
        assert arms(n)['rows'] == {'bagging_freq': 1}
        assert arms(n)['combined'] == dict(base.arms(n)['schedule'], bagging_freq=1)


def test_roots():
    text = ('[bagging_fraction: 0.85]\n[bagging_freq: 1]\n[extra_trees: 0]\n'
            '[num_threads: 8]\n[num_iterations: 100]\n[learning_rate: 0.1]\n'
            '[early_stopping_round: 30]\n[max_depth: -1]\n[num_leaves: 16]\n'
            '[min_data_in_leaf: 20]\nTree=0\nnum_leaves=2\nleaf_count=26 59\ninternal_count=85\n')
    params = arms(100)['combined']
    assert inspect_sample(text, params, 100, 1, 2)[1]['fraction'] == .85
    for bad in [text.replace('85\n', '86\n'), text.replace('16]', '31]'),
                text.replace('freq: 1', 'freq: 0'), text.replace('26 59', '26 58')]:
        with pytest.raises(AssertionError):
            inspect_sample(bad, params, 100, 1, 2)


@pytest.mark.parametrize('rate,sign', [(60, 1), (99, -1)])
def test_calibration(rate, sign):
    p = np.tile([.85, .10, .05], (1000, 1))
    y = (np.arange(1000) % 100 >= rate).astype(int)
    record = calibrate(p, y)
    assert sign*(record['full']-1) > 0 and record['crossfit'] < record['raw']
    assert np.array_equal(scale(p, record['full']).argmax(1), p.argmax(1))
    with pytest.raises(AssertionError):
        scale(p, .49)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 360), (3, 600), (2, 10002)])
def test_matched_pipeline(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104868+k).normal(size=(n+60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n+60) % 7)
    y = np.arange(n+60) % k
    x['a'] += y
    ref = tmp_path/'control'
    ref.mkdir()
    np.save(ref/'train.npy', y[:n])
    for a in ('native', 'schedule'):
        p = base.fit_arm(a, x.iloc[:n], y[:n], x.iloc[n:], ref, time.monotonic()+120)
    np.savez(ref/'predictions.npz', primary=p)
    experiment(x.iloc[:n], y[:n], x.iloc[n:], tmp_path)
    for folder in (ref, tmp_path):
        np.save(folder/'truth.npy', y[n:])
    record = audit(tmp_path, ref)
    assert set(record['scores']) == {'native', 'schedule', 'rows', 'combined'}
    assert (record['calibration'] is None) == (k == 2)
    assert .8 < record['structure']['combined']['fraction'] < .9
    if n > 5000:
        assert record['structure']['combined']['max_leaves'] > 31
    path = tmp_path/'combined.json'
    rec = json.loads(path.read_text())
    path.rename(tmp_path/'original.json')
    rec['split'][0][1] = 'corrupt'
    base.save(path, rec)
    with pytest.raises(AssertionError):
        audit(tmp_path, ref)
