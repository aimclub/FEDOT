import sys

import numpy as np
import pandas as pd
import pytest

from leaf_schedule import arms, audit, experiment, inspect_model


def test_jobs(tmp_path):
    from run_leaf_schedule import jobs, command, queue
    plan = dict(hypothesis='H63', tasks=[dict(name=str(i), suite='small', openml_task_id=i)
                                       for i in range(39)], folds=[3], constraint='1h8c')
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [13]*3
    assert len({j['task'] for b in batches for j in b}) == 39
    assert all(j['fold'] == 3 and j['seed'] == 104732 for b in batches for j in b)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert '--extra=seed=104732' in args and 'fedot.h63.small.0.fold3.leaves' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']


@pytest.mark.parametrize('n,at,above', [(5000, 16, 32), (10000, 32, 64), (20000, 64, 32),
                                       (50000, 32, 64), (100000, 64, 128), (300000, 128, 244)])
def test_boundaries(n, at, above):
    assert arms(n)['schedule'] == {'num_leaves': at}
    assert arms(n+1)['schedule'] == {'num_leaves': above}
    assert arms(n)['native'] == {}
    assert list(arms(n+1)) == ['native', 'schedule']
    if n == 5000:
        assert arms(n)['joint'] == {'min_data_in_leaf': 3, 'num_leaves': 16}
        assert arms(n)['minimum'] == {'min_data_in_leaf': 3}


def test_native_text_checks():
    text = ('[bagging_fraction: 0.85]\n[bagging_freq: 0]\n[extra_trees: 0]\n'
            '[num_threads: 8]\n[num_iterations: 100]\n[learning_rate: 0.1]\n'
            '[early_stopping_round: 30]\n[max_depth: -1]\n[num_leaves: 16]\n'
            '[min_data_in_leaf: 20]\nTree=0\nnum_leaves=2\nleaf_count=26 74\n')
    expected = arms(100)['schedule']
    assert inspect_model(text, expected, 100, 1, 2)[1]['median'] == 2
    for bad in [text.replace('26 74', '26 73'), text.replace('16]', '31]'),
                text.replace('Tree=0', 'Tree=1'), text.replace('leaves=2', 'leaves=17')]:
        with pytest.raises(AssertionError):
            inspect_model(bad, expected, 100, 1, 2)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(2, 360), (3, 240), (2, 10002)])
def test_experiment(k, n, tmp_path):
    x = pd.DataFrame(np.random.RandomState(104864+k).normal(size=(n+30, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n+30) % 5)
    y = np.arange(n+30) % k
    x['a'] += y
    p, _ = experiment(x.iloc[:n], y[:n], x.iloc[n:], tmp_path)
    np.save(tmp_path/'truth.npy', y[n:])
    record = audit(tmp_path)
    assert set(record['scores']) == set(arms(n)) and p.shape == (30, k)
    assert record['eval_rows'] > 0
    assert record['structure']['schedule']['limit'] == (16 if n <= 5000 else 64)
    if n > 5000:
        assert record['structure']['schedule']['max_leaves'] > 31
    file = tmp_path/'schedule.npz'
    file.rename(tmp_path/'original.npz')
    np.savez(file, idx=np.arange(len(p))[::-1], p=p)
    with pytest.raises(AssertionError):
        audit(tmp_path)
