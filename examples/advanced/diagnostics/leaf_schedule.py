"""H63/H64. Row-count leaf schedule and small-sample minimum leaf size."""
from bisect import bisect_left
from datetime import timedelta
import gzip
from statistics import median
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

SEED = 104732
THRESHOLDS = (5000, 10000, 20000, 50000, 100000, 300000)
LEAVES = (16, 32, 64, 32, 64, 128, 244)


def arms(n):
    """Use outer TRAIN size before FEDOT splits its internal validation set."""
    assert n > 0
    leaves = LEAVES[bisect_left(THRESHOLDS, n)]
    result = {'native': {}, 'schedule': {'num_leaves': leaves}}
    if n <= 5000:
        result.update(minimum={'min_data_in_leaf': 3}, joint={'num_leaves': leaves, 'min_data_in_leaf': 3})
    return result


def fingerprint(x, y):
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(pd.DataFrame(x)).values.tobytes())
    digest.update(np.asarray(y).ravel().astype('int64').tobytes())
    return [len(x), digest.hexdigest()]


def inspect_model(text, expected, size, rounds, classes):
    """Parse the native LightGBM text, counting every retained tree."""
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    limit = expected.get('num_leaves', 31)
    minimum = expected.get('min_data_in_leaf', 20)
    assert int(params['num_leaves']) == limit and int(params['min_data_in_leaf']) == minimum
    assert int(params['bagging_freq']) == 0 and float(params['bagging_fraction']) == .85
    assert int(params['extra_trees']) == 0 and int(params['num_threads']) == 8
    assert int(params['num_iterations']) == 100 and int(params['early_stopping_round']) == 30
    assert float(params['learning_rate']) == .1 and int(params['max_depth']) == -1
    counts = [int(x) for x in re.findall(r'^num_leaves=(\d+)$', text, re.M)]
    per_round = 1 if classes == 2 else classes
    assert len(counts) == rounds*per_round and 1 <= rounds <= 100
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(len(counts)))
    assert 1 <= min(counts) <= max(counts) <= limit
    histograms = re.findall(r'^leaf_count=(.*)$', text, re.M)
    assert len(histograms) == len(counts)
    tiny, total = 0, 0
    for length, values in zip(counts, histograms):
        rows = list(map(int, values.split()))
        # LightGBM can emit a constant tree with a zero-count sentinel.
        if length == 1 and rows in ([], [0]):
            continue
        assert len(rows) == length and sum(rows) == size and min(rows) >= 0
        tiny += sum(v < 20 for v in rows)
        total += len(rows)
    info = dict(limit=limit, minimum=minimum, trees=len(counts), median=median(counts),
                max_leaves=max(counts), at_limit=counts.count(limit),
                small_leaves=tiny, measured_leaves=total)
    return params, info


def fit_arm(name, x, y, test, folder, deadline):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    set_random_seed(SEED)
    node = PipelineNode('lgbm')
    node.parameters = arms(len(y))[name].copy()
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
        raise TimeoutError('No remaining H63 fit time')
    with patch.object(LGBMClassifier, 'fit', observe):
        pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=cap))
    split, = calls
    fitted = node.fitted_operation.model
    assert np.array_equal(fitted.classes_, np.unique(y))
    booster = fitted.booster_
    text = booster.model_to_string(num_iteration=-1)
    inspect_model(text, arms(len(y))[name], split[0][0], booster.current_iteration(), len(fitted.classes_))
    with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as out:
        out.write(text)
    del text
    curve = {k: {m: list(map(float, v)) for m, v in metrics.items()}
             for k, metrics in fitted.evals_result_.items()}
    save(folder/f'{name}-curve.json', curve)
    idx = np.arange(len(test))
    output = pipe.predict(dataset(test, idx), output_mode='full_probs')
    assert np.array_equal(output.idx, idx)
    p = valid(output.predict, len(idx), len(np.unique(y)))
    np.savez(folder/f'{name}.npz', idx=idx, p=p)
    save(folder/f'{name}.json', dict(name=name, seed=SEED, split=split, graph=node.descriptive_id,
                                    params=arms(len(y))[name], classes=fitted.classes_.tolist(), cap=cap,
                                    rounds=booster.current_iteration(), seconds=time.monotonic()-start))
    return p


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    with threadpool_limits(limits=8):
        for name in arms(len(y)):
            p = fit_arm(name, x, y, test, folder, start+3240)
            if name == 'schedule':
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
    scores, rounds, structure = {}, {}, {}
    duration = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < duration <= 3240
    elapsed = 0.
    for name in arms(len(y)):
        rec = json.loads((folder/f'{name}.json').read_text())
        assert rec['params'] == arms(len(y))[name] and rec['seed'] == SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 1 <= rec['rounds'] <= 100
        assert 0 < rec['cap'] <= 324 and 0 < rec['seconds'] <= duration
        elapsed += rec['seconds']
        fit, ev = rec['split']
        assert fit[0] > 0 and ev[0] >= 0 and fit[0]+ev[0] == len(y)
        with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params, structure[name] = inspect_model(model.read(), rec['params'], fit[0], rec['rounds'], k)
        curve = json.loads((folder/f'{name}-curve.json').read_text())
        if ev[0]:
            key = 'multi_logloss' if k > 2 else 'binary_logloss'
            values = curve['valid_0'][key]
            assert rec['rounds'] <= len(values) <= 100 and np.isfinite(values).all()
        invariant = {key: value for key, value in params.items() if key not in ('num_leaves', 'min_data_in_leaf')}
        if name == 'native':
            control = rec['split'], invariant
        assert control == (rec['split'], invariant)
        rounds[name] = rec['rounds']
        with np.load(folder/f'{name}.npz') as data:
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            p = valid(data['p'], len(truth), k)
            if name == 'schedule':
                with np.load(folder/'predictions.npz') as exported:
                    assert np.array_equal(p, exported['primary'])
            scores[name] = loss(truth, p)
    assert elapsed <= duration
    return dict(metric='1-auc' if k == 2 else 'logloss', scores=scores, rounds=rounds,
                fit_rows=fit[0], eval_rows=ev[0], train_rows=len(y), structure=structure)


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
