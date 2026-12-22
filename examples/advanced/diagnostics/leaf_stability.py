"""H76/H77. Bound Newton steps or smooth the path. Keep TRAIN decisions independent."""
import gc
import gzip
import hashlib
import json
import re
import time
from unittest.mock import patch

import numpy as np

import rate_transfer as transfer
from rate_evidence import SIZE_RULE, inspect_rate
from stack_capacity import save, valid

base = transfer.base
OPTIONS = {'bounded': {'max_delta_step': 1.}, 'smooth': {'path_smooth': 20.}}


def arms(n):
    baseline = dict(SIZE_RULE(n)['schedule'], bagging_freq=1, learning_rate=.1)
    return {name: dict(baseline, **opts) for name, opts in OPTIONS.items()}


def updates(text, classes):
    # The first tree per class can include the initial score.
    lines = re.findall(r'^leaf_value=(.*)$', text, re.M)[classes:]
    values = [abs(float(value)) for line in lines for value in line.split()]
    assert np.isfinite(values).all()
    return dict(leaves=len(values), maximum=max(values, default=0.),
                over=sum(v > .100000001 for v in values),
                at=sum(abs(v - .1) <= 1e-9 for v in values))


def inspect(text, expected, size, rounds, classes):
    params, stats = inspect_rate(text, expected, size, rounds, classes)
    for key in ('path_smooth', 'max_delta_step'):
        assert float(params.pop(key)) == expected.get(key, 0)
    stats.update(updates(text, classes))
    values = re.findall(r'^leaf_value=(.*)$', text, re.M)[classes:]
    stats['leaf_sha256'] = hashlib.sha256('\n'.join(values).encode()).hexdigest()
    if 'max_delta_step' in expected:
        assert stats['over'] == 0
    return params, stats


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder / 'train.npy', y)
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', arms), \
            patch.object(base, 'inspect_model', inspect):
        primary = transfer.fit('bounded', x, y, test, folder, start + 3240)
        gc.collect()
        try:
            transfer.fit('smooth', x, y, x[:32], folder, start + 3240)
        except Exception as exc:
            save(folder / 'smooth-failed.json', dict(error=type(exc).__name__))
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, reference):
    y = np.load(folder / 'train.npy')
    assert np.array_equal(y, np.load(reference / 'train.npy'))
    k = len(np.unique(y))
    assert k > 2 and np.array_equal(np.unique(y), np.arange(k))
    settings = {'combined': transfer.arms(len(y))['combined'], **arms(len(y))}
    result = {}
    elapsed = 0.
    for name, expected in settings.items():
        src = reference if name == 'combined' else folder
        if name == 'smooth' and (folder / 'smooth-failed.json').exists():
            continue
        rec = json.loads((src / f'{name}.json').read_text())
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        if src == folder:
            elapsed += rec['seconds']
        train, ev = rec['split']
        assert train[0] + ev[0] == len(y) and min(train[0], ev[0]) > 0
        rounds = rec['rounds']
        with gzip.open(src / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params, stats = inspect(model.read(), expected, train[0], rounds, k)
        curve = json.loads((src / f'{name}-curve.json').read_text())['valid_0']['multi_logloss']
        assert rounds <= len(curve) <= 100 and np.isfinite(curve).all() and min(curve) > 0
        assert json.loads((src / f'{name}-rates.json').read_text()) == [.1] * len(curve)
        with np.load(src / f'{name}-validation.npz') as data:
            labels = data['y']
            assert labels.shape == (ev[0],) and np.isin(labels, np.arange(k)).all()
            value = transfer.validation_loss(valid(data['p'], ev[0], k), labels)
        if name == 'combined':
            control = rec['split'], params
            control_labels = labels
        assert control == (rec['split'], params) and np.array_equal(labels, control_labels)
        assert value > 0 and min(abs(v - value) for v in curve) < 1e-7
        result[name] = dict(loss=value, paid=len(curve), retained=rounds, seconds=rec['seconds'], **stats)
    assert elapsed <= json.loads((folder / 'duration.json').read_text())['seconds'] <= 3240
    return dict(n=len(y), classes=k, split=control[0], cells=result)


def run(dataset, config):
    with patch.object(base, 'experiment', experiment):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
