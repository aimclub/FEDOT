import sys

import numpy as np
import pandas as pd
import pytest

from split_sampling import ARMS, audit, experiment, fingerprint, inspect_model


def test_jobs(tmp_path):
    from run_split_sampling import jobs, command, queue
    plan = dict(hypothesis='H61', tasks=[dict(name=str(i), suite='small', openml_task_id=i)
                                       for i in range(39)], folds=[2], constraint='1h8c')
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [13]*3
    assert len({j['task'] for b in batches for j in b}) == 39
    assert all(j['fold'] == 2 and j['seed'] == 104731 for b in batches for j in b)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert '--extra=seed=104731' in args and 'fedot.h61.small.0.fold2.sampling' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']


def test_canonical():
    text = ('[bagging_fraction: 0.85]\n[bagging_freq: 1]\n[extra_trees: 0]\n'
            '[num_threads: 8]\n[num_iterations: 100]\ninternal_count=81 40 20\n')
    assert inspect_model(text, 'rows', 100)[1] == [81]
    for arm in ('xt', 'both', 'native'):
        with pytest.raises(AssertionError):
            inspect_model(text, arm, 100)
    with pytest.raises(AssertionError):
        inspect_model(text.replace('freq: 1', 'freq: 0'), 'native', 100)


def test_fingerprint():
    x = np.arange(60).reshape(20, 3)
    y = np.arange(20) % 2
    assert fingerprint(x, y) != fingerprint(x[::-1], y)
    assert fingerprint(x, y) != fingerprint(x, y[::-1])


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k', [2, 3])
def test_experiment(k, tmp_path):
    x = pd.DataFrame(np.random.RandomState(104862+k).normal(size=(210, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(210) % 5)
    y = np.arange(210) % k
    x['a'] += y
    p, _ = experiment(x.iloc[:180], y[:180], x.iloc[180:], tmp_path)
    np.save(tmp_path/'truth.npy', y[180:])
    record = audit(tmp_path)
    assert set(record['scores']) == set(ARMS) and p.shape == (30, k)
    assert all(record['sampled'].values()) and record['eval_rows'] > 0
    file = tmp_path/'rows.npz'
    file.rename(tmp_path/'original.npz')
    np.savez(file, idx=np.arange(len(p))[::-1], p=p)
    with pytest.raises(AssertionError):
        audit(tmp_path)
