import gzip
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from continue_stopped_pilot import experiment, score
from run_continue_stopped_pilot import check, command, jobs
from stack_capacity import dataset, save


def test_recovery_jobs(tmp_path):
    plan = dict(hypothesis='H119', folds=[0, 3])
    batch = jobs(plan, 'dysprosium')
    assert [r['seed'] for r in batch] == [104916, 104919]
    args = command(tmp_path, tmp_path, tmp_path, batch[0])
    assert 'fedot.h119.large.Dionis.fold0.continue' in args
    assert not any('_h106=' in s for s in args)
    with pytest.raises(AssertionError):
        jobs(dict(plan, folds=[0, 0]), 'dysprosium')


def test_validation():
    assert score(np.array([[.2, .8], [.8, .2]]), np.array([1, 0])) == pytest.approx(-np.log(.8))
    with pytest.raises(AssertionError):
        score(np.array([[0., 1.]]), [0])


def fixture(root):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from leaf_schedule import fingerprint
    from lightgbm import LGBMClassifier
    path = root/'evidence'
    path.mkdir(parents=True)
    x = pd.DataFrame(np.random.RandomState(104872).normal(size=(120, 4)), columns=list('abcd'))
    y = np.arange(90) % 3
    np.save(path/'train.npy', y)
    set_random_seed(104916)
    node = PipelineNode('lgbm')
    node.parameters = dict(num_leaves=16, bagging_freq=1, bagging_fraction=.85,
                           learning_rate=.1, use_eval_set=True, fit_time_limit=1e-12)
    pipe = Pipeline(node)
    fit = LGBMClassifier.fit
    calls = []

    def observe(model, X, y, **kwargs):
        calls.append([fingerprint(X, y), fingerprint(*kwargs['eval_set'][0])])
        return fit(model, X, y, **kwargs)

    start = time.monotonic()
    with patch.object(LGBMClassifier, 'fit', observe):
        pipe.fit(dataset(x, np.arange(90), y), n_jobs=8)
    elapsed = time.monotonic()-start
    model = node.fitted_operation.model
    with gzip.open(path/'initial.txt.gz', 'xt', encoding='utf8') as f:
        f.write(model.booster_.model_to_string(num_iteration=-1))
    save(path/'initial.json', dict(split=calls[0], timing=[324., elapsed], curve=model.evals_result_,
                                   rounds=model.booster_.current_iteration(), classes=model.classes_.tolist()))
    save(root/'process.json', dict(seconds=elapsed))
    return x, y, path


@pytest.mark.skipif(sys.platform == 'win32', reason='Frozen host runtime required')
def test_real_continuation(tmp_path):
    x, y, old = fixture(tmp_path/'old')
    p, _, _ = experiment(x[:90], y, x[90:], tmp_path, 104916, old)
    assert p.shape == (30, 3)
    assert check(tmp_path, old, 104916)['initial'] == 2
    path = tmp_path/'selection.json'
    data = json.loads(path.read_text())
    path.rename(tmp_path/'saved.json')
    save(path, dict(data, previous=-1))
    with pytest.raises(AssertionError):
        check(tmp_path, old, 104916)


if __name__ == '__main__':
    fixture(Path(sys.argv[1]))
