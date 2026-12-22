"""H82/H83. Fit all development rows at a fixed or cross-task horizon."""
import gc
import gzip
import json
import time
from unittest.mock import patch

import numpy as np

import nested_refit as nested
from stack_capacity import save, valid


def new_models(horizons):
    """Skip any exact H78 control refit and share identical horizons."""
    assert horizons['fixed'] == 100
    result = {}
    for arm in ('fixed', 'transfer'):
        horizon = horizons[arm]
        assert 1 <= horizon <= 100 and 1 <= horizons['paid'] <= 100
        if horizon != horizons['paid']:
            result.setdefault(horizon, arm)
    return result


def experiment(x, y, test, folder, fold, horizons):
    started = time.monotonic()
    train, assess = nested.partition(y, fold)
    cfg = nested.settings(len(train), len(np.unique(y)))['control']
    np.savez(folder / 'partition.npz', train=train, assess=assess, y=y)
    models = new_models(horizons)
    assert models
    with nested.base.threadpool_limits(limits=8):
        for rounds, arm in models.items():
            _, primary = nested.fit(x, y, train, assess, arm, nested.config(cfg, rounds),
                                    folder, started + 3240, test if arm == list(models.values())[-1] else None)
            gc.collect()
    assert primary is not None
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - started
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, reference, fold, horizons):
    with np.load(folder / 'partition.npz') as data, np.load(reference / 'partition.npz') as ref:
        assert all(np.array_equal(data[key], ref[key]) for key in ('train', 'assess', 'y'))
        y = data['y']
    train, assess = nested.partition(y, fold)
    old = nested.audit(reference, fold)
    k = old['k']
    baseline = nested.settings(len(train), k)['control']
    assert horizons['paid'] == old['cells']['control']['rounds']
    cells = {key: old['cells'][key] for key in ('control', 'control_refit')}
    models = new_models(horizons)
    elapsed = 0.
    for rounds, arm in [(horizons['paid'], 'control_refit'), *models.items()]:
        path = reference if arm == 'control_refit' else folder
        rec = json.loads((path / f'{arm}.json').read_text())
        assert 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        assert rec['params'] == nested.config(baseline, rounds)
        assert rec['seed'] == nested.base.SEED and rec['classes'] == list(range(k))
        assert rec['split'] == old['splits']['_refit'] and rec['split'][1] == [0, None]
        with gzip.open(path / f'{arm}.txt.gz', 'rt', encoding='utf8') as model:
            params = nested.inspect_model(model.read(), rec['params'], k, rec['rounds'], len(train))
        if arm == 'control_refit':
            canonical = params
            continue
        assert canonical == params
        with np.load(path / f'{arm}.npz') as data:
            assert np.array_equal(data['idx'], assess)
            p = valid(data['p'], len(assess), k)
        elapsed += rec['seconds']
        cells[arm] = dict(loss=nested.transfer.validation_loss(p, y[assess]), rounds=rec['rounds'],
                          budget=rounds, seconds=rec['seconds'], rate=.1)
    assert elapsed <= json.loads((folder / 'duration.json').read_text())['seconds'] <= 3240
    for arm in ('fixed', 'transfer'):
        cells[arm] = cells[models.get(horizons[arm], 'control_refit')]
    return dict(n=len(train), k=k, assess=len(assess), fits=len(models), cells=cells, splits=old['splits'])


def run(dataset, config):
    cfg = config.framework_params
    fold = int(cfg['_assessment_fold'])
    horizons = dict(paid=int(cfg['_reference_rounds']), transfer=int(cfg['_transfer_rounds']), fixed=100)
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, fold, horizons)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
