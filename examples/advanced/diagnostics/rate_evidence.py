"""H72. Fixed-rate LightGBM measurements for exact single-node policy replay."""
from bisect import bisect_left
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np

import leaf_schedule as base
from stack_capacity import save

SIZE_RULE = base.arms
BOUNDS = (10000, 20000, 100000, 300000)
LAMA = (.01, .02, .03, .04, .05)


def arms(n):
    limit = SIZE_RULE(n)['schedule']['num_leaves']
    return {name: dict(num_leaves=limit, bagging_freq=1, learning_rate=rate)
            for name, rate in [('lama', LAMA[bisect_left(BOUNDS, n)]), ('slow', .075),
                               ('fast', .15), ('high', .2)]}


def inspect_rate(text, expected, size, rounds, classes):
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    limit = expected['num_leaves']
    assert float(params['learning_rate']) == expected.get('learning_rate', .1)
    assert int(params['num_leaves']) == limit and int(params['min_data_in_leaf']) == 20
    assert int(params['bagging_freq']) == 1 and float(params['bagging_fraction']) == .85
    assert int(params['num_threads']) == 8 and int(params['extra_trees']) == 0
    assert int(params['num_iterations']) == 100 and int(params['early_stopping_round']) == 30
    assert int(params['max_depth']) == -1 and 1 <= rounds <= 100
    count = rounds*(1 if classes == 2 else classes)
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(count))
    leaves = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    hist = re.findall(r'^leaf_count=(.*)$', text, re.M)
    assert len(leaves) == len(hist) == count and 1 <= min(leaves) <= max(leaves) <= limit
    totals = []
    for n, line in zip(leaves, hist):
        if n > 1:
            sizes = list(map(int, line.split()))
            assert len(sizes) == n and min(sizes) >= 0
            totals.append(sum(sizes))
    roots = [int(x) for x in re.findall(r'^internal_count=(\d+)', text, re.M)]
    assert totals and totals == roots and 0 < min(roots) <= max(roots) < size
    return params, dict(trees=count, median=float(np.median(leaves)), fraction=float(np.mean(roots)/size))


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', arms), \
            patch.object(base, 'inspect_model', inspect_rate):
        for name in arms(len(y)):
            try:
                # The AMLB export is fixed in advance. Other arms only need a TRAIN inference check.
                out = base.fit_arm(name, x, y, test if name == 'lama' else x[:32],
                                   folder, start+3240)
                if name == 'lama':
                    primary = out
            except TimeoutError:
                save(folder/f'{name}-timeout.json', dict(cap=324))
                if name == 'lama':
                    raise
    np.savez(folder/'predictions.npz', primary=primary)
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, reference=None):
    """No external labels, predictions or scores enter the response table."""
    y = np.load(folder/'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    duration = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < duration <= 3240
    sources = {}
    if reference is not None:
        assert np.array_equal(y, np.load(reference/'train.npy'))
        sources['combined'] = reference, dict(SIZE_RULE(len(y))['schedule'], bagging_freq=1)
    for name, params in arms(len(y)).items():
        sources[name] = folder, params
    cells, missing = {}, []
    elapsed, control = 0., None
    for name, (path, expected) in sources.items():
        if (path/f'{name}-timeout.json').exists():
            assert name not in ('combined', 'lama') and not (path/f'{name}.json').exists()
            missing.append(name)
            continue
        rec = json.loads((path/f'{name}.json').read_text())
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        if path == folder:
            elapsed += rec['seconds']
        fit, ev = rec['split']
        assert fit[0] > 0 and ev[0] > 0 and fit[0]+ev[0] == len(y)
        rounds = rec['rounds']
        with gzip.open(path/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params, stats = inspect_rate(model.read(), expected, fit[0], rounds, k)
        params.pop('learning_rate')
        if control is None:
            control = rec['split'], params
        assert control == (rec['split'], params)
        key = 'multi_logloss' if k > 2 else 'binary_logloss'
        curve = json.loads((path/f'{name}-curve.json').read_text())['valid_0'][key]
        assert rounds <= len(curve) <= 100 and np.isfinite(curve).all() and min(curve) > 0
        assert curve.index(min(curve))+1 == rounds
        cells[name] = dict(rate=expected.get('learning_rate', .1), retained=rounds, paid=len(curve),
                           loss=curve[rounds-1], seconds=rec['seconds'], **stats)
    assert elapsed <= duration
    return dict(n=len(y), leaves=arms(len(y))['lama']['num_leaves'], classes=k,
                split=control[0], cells=cells, missing=missing)


def run(dataset, config):
    with patch.object(base, 'experiment', experiment):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
