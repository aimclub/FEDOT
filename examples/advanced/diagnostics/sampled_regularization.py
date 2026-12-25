"""H143. Lower row exposure under H138 leaf safeguards and binning."""
from contextlib import contextmanager
import json
import re
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import near_full_leaves as prior
from near_full_leaves import base


FOLDS = [0, 1, 2, 5, 6, 8]
ARMS = ['plain', 'joint', 'sampled']


def split(y):
    idx = np.arange(len(y))
    pool = next(StratifiedKFold(5, shuffle=True, random_state=104890).split(idx, y))[1]
    sub = StratifiedKFold(4, shuffle=True, random_state=104938).split(pool, y[pool])
    earlier = np.concatenate([pool[next(sub)[1]] for _ in range(2)])
    assess = np.sort(pool[next(sub)[1]])
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(earlier, assess).size and np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def order(fold):
    shift = FOLDS.index(fold) % 3
    return ARMS[shift:] + ARMS[:shift]


def config(n, k, arm, width):
    assert arm in ARMS
    source = prior.config(n, k, 'plain' if arm == 'plain' else 'joint', width)
    return {key: dict(value, bagging_fraction=.3 if arm == 'sampled' else .85)
            for key, value in source.items()}


def model_check(text, params, k, actual, rows):
    canonical = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    assert canonical['data_sample_strategy'] == 'bagging'
    for key, value in dict(num_threads=8, num_leaves=params['num_leaves'], min_data_in_leaf=20,
                           max_bin=params.get('max_bin', 255), learning_rate=params['learning_rate'],
                           bagging_freq=1, bagging_fraction=params['bagging_fraction'],
                           num_iterations=params.get('n_estimators', 100),
                           path_smooth=params.get('path_smooth', 0), max_delta_step=params.get('max_delta_step', 0),
                           early_stopping_round=0 if 'n_estimators' in params else 30).items():
        assert float(canonical[key]) == value
    assert 1 <= actual <= int(canonical['num_iterations'])
    trees = actual * k
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(trees))
    sizes = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    assert len(sizes) == trees and 1 <= min(sizes) <= max(sizes) <= params['num_leaves']
    roots = list(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
    assert len(roots) == sum(size > 1 for size in sizes)
    if roots:
        assert 0 < min(roots) <= max(roots) < rows
        if rows > 1000:
            assert abs(np.median(roots)/rows-params['bagging_fraction']) < .06
    else:
        assert rows <= 90 and params['bagging_fraction'] == .3
    if 'max_delta_step' in params:
        leaves = re.findall(r'^leaf_value=(.*)$', text, re.M)[k:]
        assert all(abs(float(x)) <= params['learning_rate'] + 1e-9 for seq in leaves for x in seq.split())
    independent = ('learning_rate', 'num_iterations', 'early_stopping_round', 'bagging_fraction',
                   'max_bin', 'path_smooth', 'max_delta_step')
    return {key: value for key, value in canonical.items() if key not in independent}


@contextmanager
def settings(width):
    def parameters(n, k, arm):
        return config(n, k, arm, width)

    def inspect(text, params, k, actual, rows):
        observed = 1+int(re.search(r'^max_feature_idx=(\d+)$', text, re.M).group(1))
        assert (observed >= 256) == (width >= 256)
        return model_check(text, params, k, actual, rows)

    with patch.multiple(base, split=split, order=order, config=parameters, model_check=inspect):
        yield


def experiment(x, y, test, folder, fold):
    width = x.shape[1]
    base.save(folder/'width.json', dict(width=width))
    with settings(width):
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    width = json.loads((folder/'width.json').read_text())['width']
    with settings(width):
        result = base.audit(folder, fold)
    assert list(result['results']) == order(fold)
    return dict(result, width=width)


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(base.nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
