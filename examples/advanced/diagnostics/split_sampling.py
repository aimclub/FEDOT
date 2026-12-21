"""H61. Factorial LightGBM sampling experiment, one fixed pipeline per cell."""
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stack_capacity import dataset, loss, save, valid

SEED = 104731
ARMS = {'native': {}, 'rows': {'bagging_freq': 1}, 'xt': {'extra_trees': True},
        'both': {'bagging_freq': 1, 'extra_trees': True}}


def fingerprint(x, y):
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(pd.DataFrame(x)).values.tobytes())
    digest.update(np.asarray(y).ravel().astype('int64').tobytes())
    return [len(x), digest.hexdigest()]


def inspect_model(text, name, size):
    """Read canonical native parameters after alias resolution and actual tree counts."""
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    expected = ARMS[name]
    assert int(params['bagging_freq']) == expected.get('bagging_freq', 0)
    assert float(params['bagging_fraction']) == .85
    assert int(params['extra_trees']) == int(expected.get('extra_trees', False))
    assert int(params['num_threads']) == 8 and int(params['num_iterations']) == 100
    roots = [int(line.split()[0]) for line in re.findall(r'^internal_count=(.+)$', text, re.M)]
    assert all(0 < n <= size for n in roots)
    if 'bagging_freq' not in expected:
        assert all(n == size for n in roots)
    return params, roots


def fit_arm(name, x, y, test, folder, deadline):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    set_random_seed(SEED)
    node = PipelineNode('lgbm')
    node.parameters = ARMS[name].copy()
    pipe = Pipeline(node)
    inputs = dataset(x, np.arange(len(y)), y)
    original = LGBMClassifier.fit
    calls = []

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        assert len(ev) <= 1
        calls.append([fingerprint(X, y), fingerprint(*ev[0]) if ev else [0, None]])
        return original(model, X, y, **kwargs)

    cap = min(324., deadline-time.monotonic())
    if cap < 1:
        raise TimeoutError('No remaining H61 fit time')
    with patch.object(LGBMClassifier, 'fit', observe):
        pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=cap))
    split, = calls
    fitted = node.fitted_operation.model
    assert np.array_equal(fitted.classes_, np.unique(y))
    booster = fitted.booster_
    text = booster.model_to_string(num_iteration=5)
    inspect_model(text, name, split[0][0])
    with (folder/f'{name}.txt').open('x') as out:
        out.write(text)
    idx = np.arange(len(test))
    output = pipe.predict(dataset(test, idx), output_mode='full_probs')
    assert np.array_equal(output.idx, idx)
    p = valid(output.predict, len(idx), len(np.unique(y)))
    np.savez(folder/f'{name}.npz', idx=idx, p=p)
    save(folder/f'{name}.json', dict(name=name, seed=SEED, split=split, graph=node.descriptive_id,
                                    params=ARMS[name], classes=fitted.classes_.tolist(), cap=cap,
                                    rounds=booster.current_iteration(), seconds=time.monotonic()-start))
    return p


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    with threadpool_limits(limits=8):
        for name in ARMS:
            p = fit_arm(name, x, y, test, folder, start+3240)
            if name == 'rows':
                primary = p
            gc.collect()
    np.savez(folder/'predictions.npz', primary=primary)
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder):
    truth = np.load(folder/'truth.npy')
    y = np.load(folder/'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    assert np.isin(truth, np.arange(k)).all()
    scores, rounds, roots = {}, {}, {}
    duration = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < duration <= 3240
    elapsed = 0.
    for name in ARMS:
        rec = json.loads((folder/f'{name}.json').read_text())
        assert rec['params'] == ARMS[name] and rec['seed'] == SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 1 <= rec['rounds'] <= 100
        assert 0 < rec['cap'] <= 324 and 0 < rec['seconds'] <= duration
        elapsed += rec['seconds']
        fit, ev = rec['split']
        assert fit[0] > 0 and ev[0] >= 0 and fit[0]+ev[0] == len(y)
        params, counts = inspect_model((folder/f'{name}.txt').read_text(), name, fit[0])
        invariant = {key: value for key, value in params.items() if key not in ('bagging_freq', 'extra_trees')}
        if name == 'native':
            control = rec['split'], invariant
        assert control == (rec['split'], invariant)
        rounds[name] = rec['rounds']
        roots[name] = counts
        with np.load(folder/f'{name}.npz') as data:
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            p = valid(data['p'], len(truth), k)
            if name == 'rows':
                with np.load(folder/'predictions.npz') as exported:
                    assert np.array_equal(p, exported['primary'])
            scores[name] = loss(truth, p)
    assert elapsed <= duration
    return dict(metric='1-auc' if k == 2 else 'logloss', scores=scores, rounds=rounds,
                fit_rows=fit[0], eval_rows=ev[0], roots=roots,
                sampled={n: any(v < fit[0] for v in roots[n]) for n in ('rows', 'both')})


def run(dataset, config):
    from frameworks.shared.callee import result
    assert config.cores == 8 and config.max_runtime_seconds == 3600 and int(config.seed) == SEED
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder = Path(config.framework_params['_capacity_dir'])
    p, elapsed = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                            dataset.test.X, folder)
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=elapsed, predict_duration=0.)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
