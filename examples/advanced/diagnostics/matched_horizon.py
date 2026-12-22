"""H93-H94. Separate stopping-horizon effects from the two leaf safeguards."""
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import support_transfer as support
from stack_capacity import save, valid

nested = support.nested
inspect = support.leaf.inspect


def settings(n, k):
    cfg = support.settings(n, k)['control']
    return dict(joint=dict(cfg, max_delta_step=1., path_smooth=20.))


def horizon(source):
    rec = json.loads((source / 'control.json').read_text())
    assert rec['params']['learning_rate'] == .1 and rec['seed'] == nested.base.SEED
    assert 1 <= rec['rounds'] <= 100
    return rec['rounds']


def experiment(x, y, test, folder, source):
    start = time.monotonic()
    train, assess = support.partition(y, 0)
    with np.load(source / 'partition.npz') as data:
        assert all(np.array_equal(data[k], v) for k, v in [('y', y), ('train', train), ('assess', assess)])
    paid = horizon(source)
    np.savez(folder / 'partition.npz', y=y, train=train, assess=assess)
    cfg = settings(len(train), len(np.unique(y)))['joint']
    with nested.base.threadpool_limits(limits=8), patch.object(nested, 'inspect_model', inspect):
        own, _ = nested.fit(x, y, train, assess, 'joint', cfg, folder, start + 3240)
        gc.collect()
        _, primary = nested.fit(x, y, train, assess, 'joint_refit', nested.config(cfg, own),
                                folder, start + 3240, test)
        if own != paid:
            gc.collect()
            nested.fit(x, y, train, assess, 'matched', nested.config(cfg, paid), folder, start + 3240)
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, source):
    old = support.audit(source)
    with np.load(folder / 'partition.npz') as data, np.load(source / 'partition.npz') as ref:
        assert all(np.array_equal(data[key], ref[key]) for key in ('train', 'assess', 'y'))
        y, assess = data['y'], data['assess']
    with patch.object(nested, 'partition', support.partition), patch.object(nested, 'settings', settings), \
            patch.object(nested, 'inspect_model', inspect):
        result = nested.audit(folder, 0)
    assert all(result[key] == old[key] for key in ('n', 'k', 'assess', 'splits'))
    cells = result['cells']
    paid = horizon(source)
    shared = paid == cells['joint']['rounds']
    assert (folder / 'matched.json').exists() != shared

    def read(path, name):
        rec = json.loads((path / f'{name}.json').read_text())
        with gzip.open(path / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params = inspect(model.read(), rec['params'], result['k'], rec['rounds'], rec['split'][0][0])
        return params, rec

    canonical, _ = read(source, 'control_refit')
    assert read(folder, 'joint_refit')[0] == canonical
    if not shared:
        params, rec = read(folder, 'matched')
        assert params == canonical and rec['split'] == old['splits']['_refit']
        assert rec['seed'] == nested.base.SEED and rec['classes'] == list(range(result['k']))
        assert rec['params'] == nested.config(settings(result['n'], result['k'])['joint'], paid)
        assert 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        with np.load(folder / 'matched.npz') as data:
            assert np.array_equal(data['idx'], assess)
            p = valid(data['p'], len(assess), result['k'])
        cells['matched'] = dict(loss=nested.transfer.validation_loss(p, y[assess]), rounds=rec['rounds'],
                                budget=paid, seconds=rec['seconds'], rate=.1)
    elapsed = json.loads((folder / 'duration.json').read_text())['seconds']
    assert sum(c['seconds'] for c in cells.values()) <= elapsed <= 3240
    if shared:
        cells['matched'] = cells['joint_refit']
    for name in ('control', 'control_refit', 'smooth', 'smooth_refit'):
        if name in old['cells']:
            cells[name] = old['cells'][name]
    return dict(**result, shared=shared)


def run(dataset, config):
    source = Path(config.framework_params['_stopping_pilot'])
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, source)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
