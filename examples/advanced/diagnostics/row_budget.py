"""H141-H142. Sample fewer rows with and without adjusting the leaf budget."""
from unittest.mock import patch
import re

import numpy as np
from sklearn.model_selection import StratifiedKFold

import histogram_throughput as base
from leaf_schedule import arms


FOLDS = [0, 1, 2, 5, 6, 8]
ARMS = ['plain', 'uniform', 'scaled']


def split(y):
    idx = np.arange(len(y))
    pool = next(StratifiedKFold(5, shuffle=True, random_state=104890).split(idx, y))[1]
    sub = StratifiedKFold(4, shuffle=True, random_state=104938).split(pool, y[pool])
    earlier = pool[next(sub)[1]]
    assess = np.sort(pool[next(sub)[1]])
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(earlier, assess).size and np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def order(fold):
    shift = FOLDS.index(fold) % 3
    return ARMS[shift:] + ARMS[:shift]


def config(n, k, arm):
    assert arm in ARMS
    leaves = arms(max(1, n*30//85) if arm == 'scaled' else n)['schedule']['num_leaves']
    return {key: dict(value, num_leaves=leaves, bagging_fraction=.85 if arm == 'plain' else .3)
            for key, value in base.prior.leaf.BASE_SETTINGS(n, k).items()}


def model_check(text, params, k, actual, rows):
    canonical = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    assert canonical['data_sample_strategy'] == 'bagging'
    for key, value in dict(num_threads=8, num_leaves=params['num_leaves'], min_data_in_leaf=20,
                           max_bin=255, learning_rate=params['learning_rate'], bagging_freq=1,
                           bagging_fraction=params['bagging_fraction'], num_iterations=params.get('n_estimators', 100),
                           early_stopping_round=0 if 'n_estimators' in params else 30).items():
        assert float(canonical[key]) == value
    assert 1 <= actual <= int(canonical['num_iterations'])
    trees = actual * (1 if k == 2 else k)
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(trees))
    sizes = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    assert len(sizes) == trees and 1 <= min(sizes) <= max(sizes) <= params['num_leaves']
    roots = list(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
    assert len(roots) == sum(size > 1 for size in sizes)
    if roots:
        assert 0 < min(roots) <= max(roots) < rows
    else:
        # The 90-row transport fixture can sample too few rows for even one split.
        assert rows <= 90 and params['bagging_fraction'] == .3 and max(sizes) == 1
    if rows > 50000:
        assert abs(np.median(roots)/rows-params['bagging_fraction']) < .03
    return {key: value for key, value in canonical.items()
            if key not in ('learning_rate', 'num_iterations', 'early_stopping_round', 'num_leaves', 'bagging_fraction')}


def settings():
    return patch.multiple(base, split=split, order=order, config=config, model_check=model_check)


def experiment(x, y, test, folder, fold):
    with settings():
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    with settings():
        result = base.audit(folder, fold)
    assert list(result['results']) == order(fold)
    for name in ARMS:
        result['results'][name]['leaves'] = config(result['n'], result['k'], name)['control']['num_leaves']
    return result


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(base.nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
