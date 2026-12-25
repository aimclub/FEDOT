"""H138. Transfer joint regularization and width-sensitive binning at 95% development size."""
from contextlib import contextmanager
import re
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import histogram_throughput as base


FOLDS = [0, 1, 2, 4, 5, 6, 7, 8, 9]


def split(y):
    idx = np.arange(len(y))
    parts = list(StratifiedKFold(5, shuffle=True, random_state=104890).split(idx, y))
    pool = parts[0][1]
    sub = next(StratifiedKFold(4, shuffle=True, random_state=104938).split(pool, y[pool]))[1]
    assess = np.sort(pool[sub])
    train = np.setdiff1d(idx, assess)
    assert all(not np.intersect1d(parts[i][1], assess).size for i in [2, 3, 4])
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def order(fold):
    return ['joint', 'plain'] if FOLDS.index(fold) % 2 else ['plain', 'joint']


def config(n, k, arm, width):
    assert arm in ('plain', 'joint')
    options = dict(fit_time_limit=81.) if k >= 100 else {}
    if arm == 'joint':
        options.update(path_smooth=20., max_delta_step=1.)
        if width >= 256:
            options.update(max_bin=63)
    return {key: dict(value, **options) for key, value in base.prior.leaf.BASE_SETTINGS(n, k).items()}


@contextmanager
def settings(width):
    def parameters(n, k, arm):
        return config(n, k, arm, width)
    with patch.multiple(base, split=split, order=order, config=parameters):
        yield


def experiment(x, y, test, folder, fold):
    width = x.shape[1]
    base.save(folder/'width.json', dict(width=width))
    with settings(width):
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    import json
    width = json.loads((folder/'width.json').read_text())['width']
    check = base.model_check

    def inspect(text, params, k, actual, rows):
        observed = 1+int(re.search(r'^max_feature_idx=(\d+)$', text, re.M).group(1))
        assert (observed >= 256) == (width >= 256)
        return check(text, params, k, actual, rows)

    with settings(width), patch.object(base, 'model_check', inspect):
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
