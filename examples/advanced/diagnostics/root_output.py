"""H139-H140. Suppress only the unused terminal TRAIN output in this isolated experiment."""
from contextlib import contextmanager
import hashlib
import json
import re
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import gradient_sampling as prior


ARMS = ['fixed', 'omit', 'support', 'fast']
BASE_PARAMS = prior.params


def partition(y):
    idx = np.arange(len(y))
    prior_rows, held = next(StratifiedKFold(5, shuffle=True, random_state=104922).split(idx, y))
    parts = StratifiedKFold(16, shuffle=True, random_state=104929).split(prior_rows, y[prior_rows])
    old = [prior_rows[next(parts)[1]] for _ in range(2)]
    assess = prior_rows[next(parts)[1]]
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(np.concatenate([held]+old), assess).size
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def params(arm):
    assert arm in ARMS
    p = BASE_PARAMS('support' if arm == 'support' else 'uniform')
    if arm in ('fixed', 'omit'):
        p['n_estimators'] = 20
    return p


def check_scope(pipe, kwargs):
    if (len(pipe.nodes) != 1 or pipe.root_node.operation.operation_type != 'lgbm'
            or pipe.root_node.fitted_operation is not None or kwargs.get('predictions_cache') is not None
            or kwargs.get('fold_id') is not None):
        raise ValueError('Expected one fresh LightGBM root and no downstream consumer or cache')


@contextmanager
def observe_fit(arm, trace):
    from fedot.core.pipelines.pipeline import Pipeline
    from lightgbm import LGBMClassifier
    fit = Pipeline.fit
    predict = LGBMClassifier.predict_proba
    skip = arm in ('omit', 'fast')

    def observe_prediction(model, X, *args, **kwargs):
        trace['native_rows'].append(len(X))
        return predict(model, X, *args, **kwargs)

    def intercept(pipe, data, **kwargs):
        check_scope(pipe, kwargs)
        op = pipe.root_node.operation
        original = op.predict_for_fit

        def terminal(fitted_operation, data, params, **extras):
            assert extras.get('predictions_cache') is None and extras.get('fold_id') is None
            trace['requested'].append(len(data.idx))
            if skip:
                return None
            start = time.monotonic()
            value = original(fitted_operation, data, params, **extras)
            trace['prediction_seconds'] = time.monotonic()-start
            return value

        with patch.object(op, 'predict_for_fit', terminal), patch.object(LGBMClassifier, 'predict_proba', observe_prediction):
            value = fit(pipe, data, **kwargs)
        assert op.predict_for_fit == original and (value is None) == skip
        trace['returned_none'] = value is None
        return value

    with patch.object(Pipeline, 'fit', intercept):
        yield


def experiment(x, y, test, folder, arm):
    trace = dict(native_rows=[], requested=[], prediction_seconds=0.)
    with patch.multiple(prior, params=params, partition=partition), observe_fit(arm, trace):
        prediction, elapsed = prior.experiment(x, y, test, folder, arm)
    prior.save(folder/'output.json', trace)
    return prediction, elapsed


def audit(folder, arm):
    hashes = {}
    original = prior.tree_check

    def inspect(text, name, n, k, rounds):
        hashes['booster'] = hashlib.sha256(text.encode()).hexdigest()
        expected = params(name)
        actual = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
        assert actual['data_sample_strategy'] == 'bagging'
        for key in ['bagging_fraction', 'bagging_freq', 'num_leaves', 'learning_rate']:
            assert float(actual[key]) == expected[key]
        for key, value in dict(num_threads=8, min_data_in_leaf=20, early_stopping_round=30,
                               num_iterations=expected['n_estimators']).items():
            assert int(actual[key]) == value
        assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(k*rounds))
        leaves = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
        roots = list(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
        assert len(leaves) == k*rounds and 1 <= min(leaves) <= max(leaves) <= 34
        assert len(roots) == sum(v>1 for v in leaves) and 0 < min(roots) <= max(roots) <= n
        return float(np.median(roots)/n)

    with patch.multiple(prior, params=params, partition=partition, tree_check=inspect):
        rec = prior.audit(folder, arm)
    assert prior.tree_check is original
    with np.load(folder/'assessment.npz') as data:
        hashes['probabilities'] = hashlib.sha256(data['primary'].tobytes()).hexdigest()
    d = json.loads((folder/'output.json').read_text())
    skip = arm in ('omit', 'fast')
    assert d['requested'] == [rec['n']] and d['returned_none'] == skip
    assert d['native_rows'] == ([] if skip else [rec['n']])
    assert 0 <= d['prediction_seconds'] < rec['fit'] and (d['prediction_seconds'] == 0) == skip
    return dict(rec, hashes=hashes, **d)


def run(dataset, config):
    arm = config.framework_params.get('_root_arm', 'omit')
    with patch.object(prior.base, 'experiment', lambda *args: experiment(*args, arm=arm)):
        return prior.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
