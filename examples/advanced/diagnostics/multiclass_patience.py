"""H153. Does a 1000-tree tail budget preserve the chosen model on Helena?"""
from contextlib import contextmanager
import gzip
import json
import re
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

from near_full_leaves import base


FOLDS = [0, 1, 2, 5, 6, 8]


def split(y):
    idx = np.arange(len(y))
    pool = next(StratifiedKFold(5, shuffle=True, random_state=104890).split(idx, y))[1]
    sub = list(StratifiedKFold(4, shuffle=True, random_state=104938).split(pool, y[pool]))
    assess = np.sort(pool[sub[3][1]])
    assert not np.intersect1d(assess, pool[np.concatenate([part[1] for part in sub[:3]])]).size
    train = np.setdiff1d(idx, assess)
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def order(fold):
    return ['plain', 'short'][::1 if FOLDS.index(fold) % 2 == 0 else -1]


def config(n, k, arm):
    assert arm in ('plain', 'short')
    cfg = base.prior.leaf.BASE_SETTINGS(n, k)['control']
    return dict(control=dict(cfg, early_stopping_rounds=30 if arm == 'plain' else 10,
                             fit_time_limit=81., deterministic=True, force_col_wise=True,
                             max_delta_step=1., path_smooth=20.))


def model_check(text, params, k, actual, rows):
    canonical = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    for key, value in dict(num_threads=8, num_leaves=params['num_leaves'], min_data_in_leaf=20,
                           max_bin=255, learning_rate=.1, bagging_freq=1, bagging_fraction=.85,
                           num_iterations=params.get('n_estimators', 100), path_smooth=20, max_delta_step=1,
                           deterministic=1, force_col_wise=1, force_row_wise=0,
                           early_stopping_round=0 if 'n_estimators' in params else params['early_stopping_rounds']).items():
        assert float(canonical[key]) == value, key
    assert canonical['data_sample_strategy'] == 'bagging'
    assert 1 <= actual <= int(canonical['num_iterations'])
    trees = actual * k
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(trees))
    sizes = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    assert len(sizes) == trees and 1 <= min(sizes) <= max(sizes) <= params['num_leaves']
    roots = list(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
    assert len(roots) == sum(size > 1 for size in sizes) and 0 < min(roots) <= max(roots) < rows
    return {key: value for key, value in canonical.items() if key not in ('num_iterations', 'early_stopping_round')}


@contextmanager
def settings():
    with patch.multiple(base, split=split, order=order, config=config, model_check=model_check):
        yield


def experiment(x, y, test, folder, fold):
    with settings():
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    with settings():
        result = base.audit(folder, fold)
    assert result['fits'] == 4 and list(result['results']) == order(fold)
    curves = {}
    regular = True
    models, predictions = {}, {}
    for arm in order(fold):
        r = result['results'][arm]
        curve = json.loads((folder/f'{arm}_initial-curve.json').read_text())
        curves[arm] = curve
        patience = 30 if arm == 'plain' else 10
        regular &= (len(curve) == min(100, r['horizon']+patience)
                    and np.argmin(curve)+1 == r['horizon'] and r['horizon'] == r['actual'])
        for suffix in ('initial', 'refit'):
            key = arm+'_'+suffix
            with gzip.open(folder/(key+'.txt.gz'), 'rt', encoding='utf8') as f:
                models[arm, suffix] = f.read().split('end of trees')[0]
            with np.load(folder/(key+'.npz')) as data:
                predictions[arm, suffix] = data['p']
    equal = {}
    for suffix in ('initial', 'refit'):
        equal[suffix] = bool(models['plain', suffix] == models['short', suffix] and
                             np.array_equal(predictions['plain', suffix], predictions['short', suffix]))
    n = min(len(curves['short']), len(curves['plain']))
    gap = max(abs(a-b) for a, b in zip(curves['short'], curves['plain']))
    return dict(result, equal=equal, regular=bool(regular), max_gap=gap,
                prefix=n == len(curves['short']) and gap <= 1e-12)


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(base.nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
