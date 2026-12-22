"""H90-H92. Test conditional pilot omission and two refit policies on fresh TRAIN partitions."""
import gc
import gzip
import json
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import nested_stability as leaf
from stack_capacity import save, valid

nested = leaf.nested


def partition(y, part):
    assert part == 0 and np.bincount(y).min() >= 5
    split = StratifiedKFold(5, shuffle=True, random_state=104890)
    train, assess = next(split.split(np.zeros(len(y)), y))
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def settings(n, k):
    cfg = leaf.BASE_SETTINGS(n, k)
    if k >= 10:
        cfg['smooth'] = dict(cfg['control'], path_smooth=20.)
    return cfg


def skip_pilot(counts):
    assert len(counts) >= 2 and min(counts) > 0
    return bool(min(counts) >= 1000)


def experiment(x, y, test, folder):
    from fedot.core.pipelines.pipeline import Pipeline

    started = time.monotonic()
    train, assess = partition(y, 0)
    counts = np.bincount(y[train])
    omit = skip_pilot(counts)
    cfg = settings(len(train), len(counts))
    save(folder / 'decision.json', dict(skip=omit, counts=counts.tolist(), seed=104890))
    np.savez(folder / 'partition.npz', train=train, assess=assess, y=y)
    original = Pipeline.fit
    timings = {}

    def timed(pipe, *args, **kwargs):
        start = time.monotonic()
        result = original(pipe, *args, **kwargs)
        assert current not in timings
        timings[current] = time.monotonic() - start
        return result

    with nested.base.threadpool_limits(limits=8), patch.object(Pipeline, 'fit', timed), \
            patch.object(nested, 'inspect_model', leaf.inspect):
        for arm, params in cfg.items():
            current = arm
            rounds, _ = nested.fit(x, y, train, assess, current, params, folder, started + 3240)
            gc.collect()
            current = arm + '_refit'
            _, export = nested.fit(x, y, train, assess, current, nested.config(params, rounds),
                                   folder, started + 3240, test if arm == 'control' else None)
            gc.collect()
            if arm == 'control':
                primary = export
                if omit and rounds != 100:
                    current = 'fixed'
                    nested.fit(x, y, train, assess, current, nested.config(params, 100), folder, started + 3240)
                    gc.collect()
    np.savez(folder / 'predictions.npz', primary=primary)
    save(folder / 'fit-times.json', timings)
    elapsed = time.monotonic() - started
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder):
    with patch.object(nested, 'partition', partition), patch.object(nested, 'settings', settings), \
            patch.object(nested, 'inspect_model', leaf.inspect):
        result = nested.audit(folder, 0)
    with np.load(folder / 'partition.npz') as data:
        y = data['y']
        train, assess = partition(y, 0)
    counts = np.bincount(y[train]).tolist()
    omit = skip_pilot(counts)
    decision = json.loads((folder / 'decision.json').read_text())
    assert decision == dict(skip=omit, counts=counts, seed=104890)
    cells = result['cells']
    needed = omit and cells['control']['rounds'] != 100
    assert (folder / 'fixed.json').exists() == needed
    if needed:
        def model(name, rounds):
            rec = json.loads((folder / f'{name}.json').read_text())
            assert rec['split'] == result['splits']['_refit'] and rec['seed'] == nested.base.SEED
            assert rec['classes'] == list(range(len(counts))) and 0 < rec['cap'] <= 324
            assert rec['params'] == nested.config(settings(len(train), len(counts))['control'], rounds)
            with gzip.open(folder / f'{name}.txt.gz', 'rt', encoding='utf8') as booster:
                params = leaf.inspect(booster.read(), rec['params'], len(counts), rec['rounds'], len(train))
            return params, rec

        canonical, fixed = model('fixed', 100)
        assert canonical == model('control_refit', cells['control']['rounds'])[0]
        with np.load(folder / 'fixed.npz') as data:
            assert np.array_equal(data['idx'], assess)
            p = valid(data['p'], len(assess), len(counts))
        cells['fixed'] = dict(loss=nested.transfer.validation_loss(p, y[assess]), rounds=fixed['rounds'],
                              budget=100, seconds=fixed['seconds'], rate=.1)
    times = json.loads((folder / 'fit-times.json').read_text())
    assert times.keys() == cells.keys()
    for arm, seconds in times.items():
        assert 0 < seconds <= cells[arm]['seconds']
        cells[arm]['fit_seconds'] = seconds
    assert sum(c['seconds'] for c in cells.values()) <= json.loads((folder / 'duration.json').read_text())['seconds']
    return dict(**result, counts=counts, skip=omit)


def run(dataset, config):
    with patch.object(nested.base, 'experiment', experiment):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
