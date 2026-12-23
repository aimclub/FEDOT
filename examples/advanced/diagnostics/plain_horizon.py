"""H109. Fill only the missing cell of the two by two TRAIN experiment."""
import gzip
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import support_transfer as support
from stack_capacity import save, valid

nested = support.nested


def horizon(source):
    def read(name):
        return json.loads((source / f'{name}.json').read_text())

    joint, plain = read('joint'), read('matched')
    assert joint['params']['learning_rate'] == .1 and joint['params']['max_delta_step'] == 1.
    assert joint['params']['path_smooth'] == 20. and joint['seed'] == nested.base.SEED
    assert 1 <= plain['params']['n_estimators'] < joint['rounds'] <= 100
    return joint['rounds']


def experiment(x, y, test, folder, source):
    start = time.monotonic()
    train, assess = support.partition(y, 0)
    with np.load(source / 'partition.npz') as data:
        assert all(np.array_equal(data[k], v) for k, v in [('y', y), ('train', train), ('assess', assess)])
    rounds = horizon(source)
    cfg = support.settings(len(train), len(np.unique(y)))['control']
    np.savez(folder / 'partition.npz', y=y, train=train, assess=assess)
    with nested.base.threadpool_limits(limits=8), patch.object(nested, 'inspect_model', support.leaf.inspect):
        _, export = nested.fit(x, y, train, assess, 'plain_long', nested.config(cfg, rounds),
                               folder, start + 3240, test)
    np.savez(folder / 'predictions.npz', primary=export)
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return export, elapsed


def audit(folder, source):
    with np.load(folder / 'partition.npz') as data, np.load(source / 'partition.npz') as prior:
        assert all(np.array_equal(data[k], prior[k]) for k in ('train', 'assess', 'y'))
        y = data['y']
        train, assess = support.partition(y, 0)
        assert np.array_equal(train, data['train']) and np.array_equal(assess, data['assess'])
    k = len(np.unique(y))
    rounds = horizon(source)
    cfg = nested.config(support.settings(len(train), k)['control'], rounds)
    reference = json.loads((source / 'joint_refit.json').read_text())
    assert reference['params'] == dict(cfg, max_delta_step=1., path_smooth=20.)
    rec = json.loads((folder / 'plain_long.json').read_text())
    assert rec['params'] == cfg and rec['seed'] == reference['seed'] == nested.base.SEED
    assert rec['split'] == reference['split'] and rec['split'][1] == [0, None]
    assert rec['split'][0][0] == len(train) and rec['classes'] == list(range(k))
    assert 0 < rec['rounds'] <= rounds and 0 < rec['cap'] <= 324
    assert 0 < rec['seconds'] <= json.loads((folder / 'duration.json').read_text())['seconds'] <= 3240

    def inspect(path, name, record):
        with gzip.open(path / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            return support.leaf.inspect(model.read(), record['params'], k, record['rounds'], len(train))

    assert inspect(folder, 'plain_long', rec) == inspect(source, 'joint_refit', reference)
    assert len(list(folder.glob('*.txt.gz'))) == 1
    with np.load(folder / 'plain_long.npz') as data:
        assert np.array_equal(data['idx'], assess)
        p = valid(data['p'], len(assess), k)
    result = dict(loss=nested.transfer.validation_loss(p, y[assess]), rounds=rec['rounds'], budget=rounds,
                  split=rec['split'], seconds=rec['seconds'])
    return result, y[assess], p, np.bincount(y[train])


def run(dataset, config):
    source = Path(config.framework_params['_joint'])
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, source)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
