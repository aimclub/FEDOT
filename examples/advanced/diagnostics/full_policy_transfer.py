"""H99/H100. Full TRAIN single-node policy. Train only missing models."""
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import nested_stability as leaf
from stack_capacity import save, valid

nested = leaf.nested
base = nested.base


def route(n, classes, minimum, horizon):
    assert 1 <= horizon <= 100 and n >= minimum * classes and minimum >= 1 and classes >= 2
    if classes >= 10:
        return 'joint'
    if 85 * minimum < 100000:
        return 'paid'
    return 'shared' if horizon == 100 else 'fixed'


def read(path, name):
    return json.loads((path / f'{name}.json').read_text())


def spec(y, source):
    assert np.array_equal(y, np.load(source / 'train.npy'))
    counts = np.bincount(y)
    return [len(y), len(counts), int(min(counts)), read(source, 'combined')['rounds']]


def params(n, joint):
    plain = nested.transfer.arms(n)['combined']
    return dict(plain, max_delta_step=1., path_smooth=20.) if joint else plain


def experiment(x, y, test, folder, source, mode):
    start = time.monotonic()
    evidence = spec(y, source)
    if mode == 'smoke':
        assert source.name == 'smoke' and len(y) == 90
        mode = 'joint'
    else:
        assert mode == route(*evidence) and mode in ('joint', 'fixed')
    save(folder / 'decision.json', dict(evidence=evidence, mode=mode))
    np.save(folder / 'train.npy', y)
    cfg = params(len(y), mode == 'joint')
    arms = {}

    def inspect(text, expected, size, rounds, k):
        leaf.inspect(text, expected, k, rounds, size)

    with base.threadpool_limits(limits=8), patch.object(base, 'arms', lambda n: arms), \
            patch.object(base, 'inspect_model', inspect):
        if mode == 'joint':
            arms['pilot'] = cfg
            base.fit_arm('pilot', x, y, x[:32], folder, start + 3240)
            gc.collect()
            horizon = read(folder, 'pilot')['rounds']
        else:
            horizon = 100
        arms['candidate'] = nested.config(cfg, horizon)
        primary = base.fit_arm('candidate', x, y, test, folder, start + 3240)
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, pilot, full, mode):
    y = np.load(folder / 'train.npy')
    evidence = spec(y, pilot)
    n, k, minimum, retained = evidence
    assert np.array_equal(y, np.load(full / 'train.npy'))
    if mode == 'smoke':
        assert n == 90 and pilot.name == 'smoke'
        mode = 'joint'
    else:
        assert mode == route(*evidence) and mode in ('joint', 'fixed')
    assert read(folder, 'decision') == dict(evidence=evidence, mode=mode)
    truth = np.load(folder / 'truth.npy')
    assert np.array_equal(truth, np.load(full / 'truth.npy')) and np.isin(truth, np.arange(k)).all()
    cfg = params(n, mode == 'joint')
    elapsed = 0.
    cells = {}

    def model(path, name, expected):
        rec = read(path, name)
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        with gzip.open(path / f'{name}.txt.gz', 'rt', encoding='utf8') as booster:
            canonical = leaf.inspect(booster.read(), expected, k, rec['rounds'], rec['split'][0][0])
        return rec, canonical

    plain = params(n, False)
    first, before = model(pilot, 'combined', plain)
    paid, after = model(full, 'combined', nested.config(plain, retained))
    assert before == after and paid['split'][0][0] == n and paid['split'][1] == [0, None]
    assert (folder / 'pilot.json').exists() == (mode == 'joint')
    if mode == 'joint':
        rec, canonical = model(folder, 'pilot', cfg)
        assert canonical == before and rec['split'] == first['split']
        curve = read(folder, 'pilot-curve')['valid_0']['multi_logloss']
        horizon = rec['rounds']
        assert horizon <= len(curve) <= 100 and np.isfinite(curve).all()
        cells['pilot'] = dict(budget=len(curve), retained=horizon, seconds=rec['seconds'])
        elapsed += rec['seconds']
    else:
        horizon = 100
    final, canonical = model(folder, 'candidate', nested.config(cfg, horizon))
    assert canonical == after and final['split'] == paid['split'] and read(folder, 'candidate-curve') == {}
    cells['candidate'] = dict(budget=horizon, retained=final['rounds'], seconds=final['seconds'])
    assert elapsed + final['seconds'] <= read(folder, 'duration')['seconds'] <= 3240
    with np.load(folder / 'candidate.npz') as data, np.load(folder / 'predictions.npz') as exported:
        assert np.array_equal(data['idx'], np.arange(len(truth)))
        p = valid(data['p'], len(truth), k)
        assert np.array_equal(p, exported['primary'])
    return dict(classes=k, mode=mode, cells=cells, export='candidate', evidence=evidence,
                outer=dict(candidate=dict(logloss=nested.transfer.validation_loss(p, truth))))


def run(dataset, config):
    cfg = config.framework_params
    with patch.object(base, 'experiment', lambda *args: experiment(
            *args, Path(cfg['_stopping_pilot']), cfg['_policy_mode'])):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
