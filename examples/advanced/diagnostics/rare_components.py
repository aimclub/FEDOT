"""H110/H111. Separate the two safeguards at the same fixed horizon."""
import gc
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from plain_horizon import horizon, nested, support
from stack_capacity import save, valid


OPTIONS = {'bound': {'max_delta_step': 1.}, 'smooth': {'path_smooth': 20.}}


def configs(size, k, rounds):
    base = nested.config(support.settings(size, k)['control'], rounds)
    assert 'max_delta_step' not in base and 'path_smooth' not in base
    return {key: dict(base, **params) for key, params in OPTIONS.items()}


def experiment(x, y, test, folder, source):
    start = time.monotonic()
    train, assess = support.partition(y, 0)
    with np.load(source / 'partition.npz') as data:
        assert all(np.array_equal(data[k], v) for k, v in [('y', y), ('train', train), ('assess', assess)])
    cfg = configs(len(train), len(np.unique(y)), horizon(source))
    np.savez(folder / 'partition.npz', y=y, train=train, assess=assess)
    with nested.base.threadpool_limits(limits=8), patch.object(nested, 'inspect_model', support.leaf.inspect):
        for name, params in cfg.items():
            _, out = nested.fit(x, y, train, assess, name, params, folder, start + 3240,
                                test if name == 'bound' else None)
            if name == 'bound':
                primary = out
            gc.collect()
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, source, plain):
    from plain_horizon import audit as plain_audit
    from run_rare_horizon import diagnostics
    ref, y, _, counts = plain_audit(plain, source)
    with np.load(folder / 'partition.npz') as data, np.load(source / 'partition.npz') as joint:
        assert all(np.array_equal(data[k], joint[k]) for k in ('train', 'assess', 'y'))
        train, assess = data['train'], data['assess']
    k = len(counts)
    cfg = configs(len(train), k, horizon(source))
    assert {p.name for p in folder.glob('*.txt.gz')} == {n + '.txt.gz' for n in cfg}

    def inspect(path, name, record):
        with gzip.open(path / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            return support.leaf.inspect(model.read(), record['params'], k, record['rounds'], len(train))

    canonical = inspect(plain, 'plain_long', json.loads((plain / 'plain_long.json').read_text()))
    cells = {}
    for name, params in cfg.items():
        rec = json.loads((folder / f'{name}.json').read_text())
        assert rec['params'] == params and rec['seed'] == nested.base.SEED and rec['classes'] == list(range(k))
        assert rec['split'] == ref['split'] and rec['split'][0][0] == len(train)
        assert 0 < rec['rounds'] <= ref['budget'] and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        assert inspect(folder, name, rec) == canonical
        with np.load(folder / f'{name}.npz') as data:
            assert np.array_equal(data['idx'], assess)
            p = valid(data['p'], len(assess), k)
        loss = nested.transfer.validation_loss(p, y)
        detail = diagnostics(y, p, int(counts.argmin()), loss) if k == 2 else None
        cells[name] = dict(loss=loss, detail=detail, rounds=rec['rounds'], budget=ref['budget'], seconds=rec['seconds'])
    assert sum(c['seconds'] for c in cells.values()) <= json.loads((folder / 'duration.json').read_text())['seconds'] <= 3240
    return dict(cells=cells, plain=ref, counts=counts.tolist())


def run(dataset, config):
    source = Path(config.framework_params['_joint'])
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, source)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
