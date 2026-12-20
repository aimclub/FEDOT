import sys

import numpy as np
import pandas as pd
import pytest

from single_capacity import MODELS, audit, calibrate, choose, experiment, fit_one, spec


def test_shards_and_transport(tmp_path):
    from run_single_capacity import jobs, command, queue
    plan = dict(hypothesis='H60', tasks=[dict(name=str(i), suite='small', openml_task_id=i)
                                       for i in range(39)], folds=[1], constraint='1h8c')
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [13]*3
    assert len({j['task'] for b in batches for j in b}) == 39
    assert all(j['fold'] == 1 and j['seed'] == 104730 for b in batches for j in b)
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert '--extra=seed=104730' in args and 'fedot.h60.small.0.fold1.single' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']


def test_ties_and_selection():
    y = np.arange(60) % 2
    probs = {name: np.eye(2)[1-y] for name in MODELS}
    histories = {name: [8, 1, 5] for name in MODELS}
    assert choose(y, probs, histories)['selected'] == 'catboost'
    probs['xgboost_l2'] = np.eye(2)[y]
    c = choose(y, probs, histories)
    assert c['selected'] == 'xgboost_l2' and c['default'] == 'catboost'
    assert c['rounds'] == 5 and c['slope'] == 1.
    with pytest.raises(AssertionError):
        spec('xgboost', 101)


def test_temperature():
    y = np.arange(60) % 3
    p = .4*np.eye(3)[y]+.2
    c = choose(y, dict.fromkeys(MODELS, p), dict.fromkeys(MODELS, [1]*3))
    assert 1 < c['slope'] <= 2
    np.testing.assert_allclose(calibrate(p, c['slope']).sum(1), 1)
    p[0, 0] = np.nan
    with pytest.raises(AssertionError):
        choose(y, dict.fromkeys(MODELS, p), dict.fromkeys(MODELS, [1]*3))


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k', [2, 3])
def test_fit(tmp_path, k):
    import time
    x = pd.DataFrame(np.random.RandomState(104850+k).normal(size=(150, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(150) % 5)
    y = np.arange(150) % k
    x['a'] += y
    p, _ = experiment(x.iloc[:120], y[:120], x.iloc[120:], tmp_path, smoke=True)
    np.save(tmp_path/'truth.npy', y[120:])
    record = audit(tmp_path)
    assert len(record['scores']) == 10 and p.shape == (30, k)
    for name in MODELS[3:]:
        if name != record['choice']['selected']:
            _, rec = fit_one(x, y, np.arange(120), x, np.arange(120, 150), name,
                             tmp_path/('refit-'+name), time.monotonic()+60, 3, True)
            assert rec['eval_rows'] == 0
    file = tmp_path/'catboost-0.npz'
    with np.load(file) as part:
        idx, preds = part['idx'], part['p']
    file.rename(tmp_path/'original.npz')
    np.savez(file, idx=idx[::-1], p=preds)
    with pytest.raises(AssertionError):
        audit(tmp_path)
