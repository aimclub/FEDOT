import sys

import numpy as np
import pandas as pd
import pytest

from stack_capacity import assemble, audit, blocks, experiment, select, splits, weights


def test_queue(tmp_path):
    from run_stack_capacity import jobs, command, queue
    plan = dict(hypothesis='H59', tasks=[dict(name=str(i), suite='small', openml_task_id=i)
                                       for i in range(39)], folds=[0], constraint='1h8c')
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert [len(b) for b in batches] == [13]*3
    assert len({j['task'] for b in batches for j in b}) == 39
    args = command(tmp_path, tmp_path, tmp_path, batches[0][0])
    assert '--extra=seed=104729' in args and 'fedot.h59.small.0.fold0.capacity' in args
    assert [s for s in args if s.startswith('--extra=f.')] == [f'--extra=f._capacity_dir={tmp_path/"evidence"}']


def test_leakage_and_coverage():
    y = np.arange(60) % 3
    parts = [dict(train=t, idx=v, val=np.eye(3)[y[v]], alt=np.eye(3)[y[v]]) for t, v in splits(y)]
    assert np.array_equal(assemble(y, parts)[0], np.eye(3)[y])
    parts[0]['train'][0] = parts[0]['idx'][0]
    with pytest.raises(AssertionError):
        assemble(y, parts)


def test_selection():
    y = np.arange(12) % 2
    p = blocks(np.column_stack((1-y, y, y)), 2)
    assert select(y, p+[p[0]])[:2] == (1, 1)
    assert np.array_equal(weights(y, p), [0, 1, 0])
    with pytest.raises(AssertionError):
        blocks(np.full((10, 9), .5), 3)


@pytest.mark.skipif(sys.platform == 'win32', reason='frozen host runtime')
@pytest.mark.parametrize('k', [2, 3])
def test_real_graph(tmp_path, k):
    x = pd.DataFrame(np.random.RandomState(104820+k).normal(size=(150, 6)),
                     columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(150) % 5)
    y = np.arange(150) % k
    x['a'] += y
    p, _ = experiment(x.iloc[:120], y[:120], x.iloc[120:], tmp_path, smoke=True)
    assert p.shape == (30, k)
    np.save(tmp_path/'truth.npy', y[120:])
    assert len(audit(tmp_path)['scores']) == 10
    with np.load(tmp_path/'predictions.npz') as data:
        broken = dict(data)
    broken['D'][0] = 0
    np.savez(tmp_path/'predictions.npz', **broken)
    with pytest.raises(AssertionError):
        audit(tmp_path)
