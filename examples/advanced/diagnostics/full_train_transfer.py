"""H84/H85. Transfer the stopped iteration to all TRAIN rows exactly once."""
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import nested_refit as nested
from stack_capacity import save, valid

base = nested.base
transfer = nested.transfer


def read(folder, name):
    return json.loads((folder / f'{name}.json').read_text())


def settings(y, pilot):
    assert np.array_equal(y, np.load(pilot / 'train.npy'))
    params = {}
    for arm, expected in transfer.arms(len(y)).items():
        if arm == 'decay':
            continue
        r = read(pilot, arm)
        assert r['params'] == expected and r['seed'] == base.SEED
        assert r['classes'] == list(range(len(np.unique(y))))
        params[arm] = nested.config(expected, r['rounds'])
    return params


def experiment(x, y, test, folder, pilot):
    started = time.monotonic()
    assert len(x) == len(y)
    cfg = settings(y, pilot)
    np.save(folder / 'train.npy', y)
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', lambda n: cfg), \
            patch.object(base, 'inspect_model', lambda text, params, n, rounds, k:
                         nested.inspect_model(text, params, k, rounds, n)):
        for arm in cfg:
            primary = base.fit_arm(arm, x, y, test, folder, started + 3240)
            gc.collect()
    elapsed = time.monotonic() - started
    assert elapsed <= 3240
    np.savez(folder / 'predictions.npz', primary=primary)
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, pilot):
    old = transfer.audit(pilot, outer=False)
    y = np.load(folder / 'train.npy')
    k = old['classes']
    cfg = settings(y, pilot)
    assert old['export'] == list(cfg)[-1]
    truth = np.load(folder / 'truth.npy')
    assert truth.ndim == 1 and np.array_equal(truth, np.load(pilot / 'truth.npy'))
    assert np.isin(truth, np.arange(k)).all()
    scores, cells = {}, {}
    total = 0.
    for arm, params in cfg.items():
        rec = read(folder, arm)
        assert rec['params'] == params and rec['seed'] == base.SEED and rec['name'] == arm
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        assert rec['split'][0][0] == len(y) and rec['split'][1] == [0, None]
        assert read(folder, arm + '-curve') == {}
        first = read(pilot, arm)
        with gzip.open(pilot / f'{arm}.txt.gz', 'rt', encoding='utf8') as model:
            before = nested.inspect_model(model.read(), first['params'], k, first['rounds'], first['split'][0][0])
        with gzip.open(folder / f'{arm}.txt.gz', 'rt', encoding='utf8') as model:
            after = nested.inspect_model(model.read(), params, k, rec['rounds'], len(y))
        assert before == after
        if arm == 'combined':
            split = rec['split']
        assert rec['split'] == split
        with np.load(folder / f'{arm}.npz') as data:
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            p = valid(data['p'], len(truth), k)
            if arm == old['export']:
                with np.load(folder / 'predictions.npz') as exported:
                    assert np.array_equal(exported['primary'], p)
        scores[arm] = dict(logloss=transfer.validation_loss(p, truth))
        total += rec['seconds']
        cells[arm] = dict(budget=params['n_estimators'], retained=rec['rounds'],
                          rate=params['learning_rate'], seconds=rec['seconds'])
    assert total <= read(folder, 'duration')['seconds'] <= 3240
    return dict(n=len(y), classes=k, split=split, cells=cells, outer=scores, export=old['export'])


def run(dataset, config):
    pilot = Path(config.framework_params['_stopping_pilot'])
    with patch.object(base, 'experiment', lambda *args: experiment(*args, pilot)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
