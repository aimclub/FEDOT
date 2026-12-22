"""H73 frozen policy and H74 within-fit decay. No selection using TEST."""
import gc
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np

import leaf_schedule as base
from rate_evidence import SIZE_RULE, inspect_rate
from stack_capacity import loss, save, valid


def rate(n, leaves):
    if n <= 1000:
        return .075
    if n <= 5000:
        return .1
    if 1280 < n / leaves <= 1536:
        return .075
    if 20000 < n <= 50000:
        return .2
    if 65536 < n <= 100000:
        return .075
    return .15


def arms(n):
    leaves = SIZE_RULE(n)['schedule']['num_leaves']
    rates = dict(combined=.1, frozen=rate(n, leaves), decay=.15)
    if rates['frozen'] == rates['combined']:
        del rates['frozen']
    return {name: dict(num_leaves=leaves, bagging_freq=1, learning_rate=value)
            for name, value in rates.items()}


def inspect(text, expected, size, rounds, classes):
    # LightGBM serializes the active rate. Check the per-round trace separately.
    actual = float(re.search(r'^\[learning_rate: (.*?)\]$', text, re.M)[1])
    assert actual == expected['learning_rate'] or (expected['learning_rate'] == .15 and actual == .05)
    return inspect_rate(text, dict(expected, learning_rate=actual), size, rounds, classes)


def fit(name, x, y, test, folder, deadline):
    from lightgbm import LGBMClassifier, reset_parameter

    original = LGBMClassifier.fit
    trace, validation = [], []

    def capture(model, X, y, **kwargs):
        opts = list(kwargs.get('callbacks') or [])
        if name == 'decay':
            opts.append(reset_parameter(learning_rate=[.15] * 50 + [.05] * 50))

        def record(env):
            assert env.iteration == len(trace)
            trace.append(float(env.model.params['learning_rate']))

        record.before_iteration = True
        record.order = 15
        result = original(model, X, y, **dict(kwargs, callbacks=opts + [record]))
        (vx, vy), = kwargs['eval_set']
        validation.append((model, vx, vy))
        return result

    with patch.object(LGBMClassifier, 'fit', capture):
        out = base.fit_arm(name, x, y, test, folder, deadline)
    (model, vx, vy), = validation
    labels = np.asarray(vy).astype(int).ravel()
    p = valid(model.predict_proba(vx), len(labels), len(model.classes_))
    np.savez(folder / f'{name}-validation.npz', p=p, y=labels)
    save(folder / f'{name}-rates.json', trace)
    return out


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder / 'train.npy', y)
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', arms), \
            patch.object(base, 'inspect_model', inspect):
        for name in arms(len(y)):
            try:
                pred = fit(name, x, y, x[:32] if name == 'decay' else test, folder, start + 3240)
            except Exception as exc:
                if name != 'decay':
                    raise
                save(folder / 'decay-failed.json', dict(error=type(exc).__name__))
                break
            if name != 'decay':
                primary = pred
            gc.collect()
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def validation_loss(p, labels):
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-15, 1)).mean())


def audit(folder, outer=False):
    def read(name):
        return json.loads((folder / name).read_text())

    y = np.load(folder / 'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    duration = read('duration.json')['seconds']
    assert 0 < duration <= 3240
    cells, scores, elapsed = {}, {}, 0.
    settings = arms(len(y))
    export = 'frozen' if 'frozen' in settings else 'combined'
    if outer:
        truth = np.load(folder / 'truth.npy')
        assert truth.ndim == 1 and np.isin(truth, np.arange(k)).all()
    for name, expected in settings.items():
        if name == 'decay' and (folder / 'decay-failed.json').exists():
            continue
        rec = read(f'{name}.json')
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        elapsed += rec['seconds']
        train, ev = rec['split']
        assert train[0] > 0 and ev[0] > 0 and train[0] + ev[0] == len(y)
        rounds = rec['rounds']
        with gzip.open(folder / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params, stats = inspect(model.read(), expected, train[0], rounds, k)
        final_rate = float(params.pop('learning_rate'))
        key = 'multi_logloss' if k > 2 else 'binary_logloss'
        curve = read(f'{name}-curve.json')['valid_0'][key]
        assert rounds <= len(curve) <= 100 and np.isfinite(curve).all() and min(curve) > 0
        rates = read(f'{name}-rates.json')
        schedule = [.15] * 50 + [.05] * 50 if name == 'decay' else [expected['learning_rate']] * 100
        assert rates == schedule[:len(curve)] and final_rate in set(rates)
        with np.load(folder / f'{name}-validation.npz') as data:
            labels = data['y']
            assert labels.shape == (ev[0],) and np.isin(labels, np.arange(k)).all()
            value = validation_loss(valid(data['p'], ev[0], k), labels)
        if name == 'combined':
            control = rec['split'], params
            control_labels = labels
        assert control == (rec['split'], params) and np.array_equal(labels, control_labels)
        assert value > 0 and min(abs(v - value) for v in curve) < 1e-7
        cells[name] = dict(loss=value, paid=len(curve), retained=rounds, best=curve.index(min(curve)) + 1,
                           rate=rates[0], last=rates[-1], seconds=rec['seconds'], **stats)
        if outer and name != 'decay':
            with np.load(folder / f'{name}.npz') as data:
                assert np.array_equal(data['idx'], np.arange(len(truth)))
                p = valid(data['p'], len(truth), k)
                if name == export:
                    with np.load(folder / 'predictions.npz') as exported:
                        assert np.array_equal(exported['primary'], p)
                scores[name] = dict(competition=loss(truth, p), logloss=validation_loss(p, truth))
    assert elapsed <= duration
    return dict(n=len(y), classes=k, split=control[0], leaves=settings['combined']['num_leaves'],
                export=export, cells=cells, outer=scores)


def run(dataset, config):
    with patch.object(base, 'experiment', experiment):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
