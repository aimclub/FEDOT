"""H68 matched sampling factorial and H69 validation-only temperature fitting."""
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import KFold

import leaf_schedule as base
from stack_capacity import loss, save, valid

SIZE_RULE = base.arms


def arms(n):
    return {'rows': {'bagging_freq': 1},
            'combined': dict(SIZE_RULE(n)['schedule'], bagging_freq=1)}


def inspect_sample(text, expected, size, rounds, classes):
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    limit = expected.get('num_leaves', 31)
    assert int(params['num_leaves']) == limit and int(params['min_data_in_leaf']) == 20
    assert int(params['bagging_freq']) == 1 and float(params['bagging_fraction']) == .85
    assert int(params['num_threads']) == 8 and int(params['extra_trees']) == 0
    assert int(params['num_iterations']) == 100 and int(params['early_stopping_round']) == 30
    assert float(params['learning_rate']) == .1 and int(params['max_depth']) == -1
    per_round = 1 if classes == 2 else classes
    count = rounds*per_round
    assert 1 <= rounds <= 100
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(count))
    leaves = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    hist = re.findall(r'^leaf_count=(.*)$', text, re.M)
    assert len(leaves) == len(hist) == count and 1 <= min(leaves) <= max(leaves) <= limit
    totals = []
    for n, line in zip(leaves, hist):
        sizes = list(map(int, line.split()))
        if n == 1 and sizes in ([], [0]):
            continue
        assert len(sizes) == n and min(sizes) >= 0 and 0 < sum(sizes) <= size
        if n > 1:
            totals.append(sum(sizes))
    roots = [int(x) for x in re.findall(r'^internal_count=(\d+)', text, re.M)]
    assert totals and totals == roots and max(roots) < size
    return params, dict(limit=limit, trees=count, roots=len(roots), median=float(np.median(leaves)),
                        max_leaves=max(leaves), fraction=float(np.mean(roots)/size))


def scale(p, temperature):
    assert .5 <= temperature <= 2.
    return softmax(np.log(np.maximum(p, 1e-300))/temperature, axis=1)


def temperature(p, y):
    def objective(t):
        return loss(y, scale(p, t))

    res = minimize_scalar(objective, bounds=(.5, 2.), method='bounded', options={'maxiter': 50})
    assert res.success and np.isfinite(res.fun)
    return float(res.x) if res.fun < loss(y, p) else 1.


def calibrate(p, y):
    assert p.shape[1] > 2 and y.shape == (len(p),)
    assert np.isin(y, np.arange(p.shape[1])).all()
    valid(p, len(y), p.shape[1])
    out = np.empty_like(p)
    temps = []
    for train, test in KFold(2, shuffle=True, random_state=104869).split(y):
        t = temperature(p[train], y[train])
        out[test] = scale(p[test], t)
        temps.append(t)
    assert np.array_equal(out.argmax(1), p.argmax(1))
    return dict(raw=loss(y, p), crossfit=loss(y, out), halves=temps, full=temperature(p, y))


def experiment(x, y, test, folder):
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    fit = LGBMClassifier.fit
    validation = []

    def capture(model, X, y, **kwargs):
        result = fit(model, X, y, **kwargs)
        if len(model.classes_) > 2:
            (vx, vy), = kwargs['eval_set']
            validation.append((model, vx, vy))
        return result

    # Reuse the exact H63 fit, split observer, pipeline limit and export path.
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', arms), \
            patch.object(base, 'inspect_model', inspect_sample):
        base.fit_arm('rows', x, y, test, folder, start+3240)
        with patch.object(LGBMClassifier, 'fit', capture):
            p = base.fit_arm('combined', x, y, test, folder, start+3240)
        if p.shape[1] > 2:
            then = time.monotonic()
            (model, vx, vy), = validation
            q = model.predict_proba(vx)
            labels = np.asarray(vy).astype(int).ravel()
            cal = calibrate(q, labels)
            np.savez(folder/'validation.npz', p=q, y=labels)
            np.savez(folder/'scaled.npz', p=scale(p, cal['full']))
            save(folder/'temperature.json', dict(cal, seconds=time.monotonic()-then))
    np.savez(folder/'predictions.npz', primary=p)
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed))
    return p, elapsed


def audit(folder, reference=None):
    truth = np.load(folder/'truth.npy')
    y = np.load(folder/'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    assert np.isin(truth, np.arange(k)).all()
    sources = {}
    if reference is not None:
        assert np.array_equal(y, np.load(reference/'train.npy'))
        assert np.array_equal(truth, np.load(reference/'truth.npy'))
        for a in ('native', 'schedule'):
            sources[a] = (reference, SIZE_RULE(len(y))[a], base.inspect_model)
    for a, params in arms(len(y)).items():
        sources[a] = (folder, params, inspect_sample)
    scores, rounds, structure, internal = {}, {}, {}, {}
    duration = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < duration <= 3240
    elapsed = 0.
    control = None
    for a, (path, expected, inspect) in sources.items():
        rec = json.loads((path/f'{a}.json').read_text())
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == a
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        if path == folder:
            elapsed += rec['seconds']
        fit, ev = rec['split']
        assert fit[0] > 0 and ev[0] > 0 and fit[0]+ev[0] == len(y)
        rounds[a] = rec['rounds']
        with gzip.open(path/f'{a}.txt.gz', 'rt', encoding='utf8') as model:
            params, structure[a] = inspect(model.read(), expected, fit[0], rounds[a], k)
        frozen = {key: v for key, v in params.items() if key not in ('num_leaves', 'bagging_freq')}
        if control is None:
            control = rec['split'], frozen
        assert control == (rec['split'], frozen)
        key = 'multi_logloss' if k > 2 else 'binary_logloss'
        curve = json.loads((path/f'{a}-curve.json').read_text())['valid_0'][key]
        assert rounds[a] <= len(curve) <= 100 and np.isfinite(curve).all()
        internal[a] = curve[rounds[a]-1]
        with np.load(path/f'{a}.npz') as data:
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            p = valid(data['p'], len(truth), k)
            scores[a] = loss(truth, p)
            if a in ('schedule', 'combined'):
                with np.load(path/'predictions.npz') as exported:
                    assert np.array_equal(p, exported['primary'])
    cal = None
    if k > 2:
        cal = json.loads((folder/'temperature.json').read_text())
        with np.load(folder/'validation.npz') as v:
            assert v['y'].shape == (ev[0],) and v['p'].shape == (ev[0], k)
            assert {a: b for a, b in cal.items() if a != 'seconds'} == calibrate(v['p'], v['y'])
            assert abs(cal['raw']-internal['combined']) < 1e-7
        assert 0 < cal['seconds'] <= duration
        elapsed += cal['seconds']
        with np.load(folder/'scaled.npz') as data:
            z = valid(data['p'], len(truth), k)
            assert np.array_equal(z, scale(p, cal['full'])) and np.array_equal(z.argmax(1), p.argmax(1))
            cal['outer'] = loss(truth, z)
    assert elapsed <= duration
    return dict(metric='1-auc' if k == 2 else 'logloss', scores=scores, rounds=rounds,
                train_rows=len(y), split=control[0], structure=structure, internal=internal, calibration=cal)


def run(dataset, config):
    with patch.object(base, 'experiment', experiment):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
