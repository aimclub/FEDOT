"""H134-H135. Histogram compression on wide inputs and interaction with leaf regularization."""
from contextlib import contextmanager
import re
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import histogram_throughput as base


FOLDS = [1, 2, 6, 8]
JOINT = dict(path_smooth=20., max_delta_step=1.)
OPTIONS = dict(plain={}, bins=dict(max_bin=63), joint=JOINT, both=dict(JOINT, max_bin=63))


def order(fold, classes):
    arms = list(OPTIONS) if classes >= 10 else ['plain', 'bins']
    shift = FOLDS.index(fold) % len(arms)
    return arms[shift:]+arms[:shift]


def split(y):
    parts = list(StratifiedKFold(5, shuffle=True, random_state=104890).split(np.zeros(len(y)), y))
    train, assess = parts[4]
    assert all(not np.intersect1d(prev, assess).size for _, prev in parts[:4])
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


@contextmanager
def settings(classes):
    assert 2 <= classes < 100
    with patch.multiple(base, OPTIONS=OPTIONS, split=split, order=lambda fold: order(fold, classes)):
        yield


def experiment(x, y, test, folder, fold):
    with settings(len(np.unique(y))):
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    with np.load(folder/'partition.npz') as data:
        classes = len(np.unique(data['y']))
    original = base.model_check
    widths = set()

    def inspect(text, params, k, actual, rows):
        widths.add(1+int(re.search(r'^max_feature_idx=(\d+)$', text, re.M).group(1)))
        return original(text, params, k, actual, rows)

    with settings(classes), patch.object(base, 'model_check', inspect):
        result = base.audit(folder, fold)
    assert list(result['results']) == order(fold, classes)
    assert len(widths) == 1
    return dict(result, width=widths.pop())


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 1))
    with patch.object(base.nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
