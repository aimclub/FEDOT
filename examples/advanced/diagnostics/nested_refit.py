"""H78 and H79. Disjoint TRAIN assessment for rate adaptation and full refit."""
from datetime import timedelta
import gc
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import rate_transfer as transfer
from stack_capacity import dataset, save, valid

base = transfer.base
SEED = 104878


def partition(y, fold):
    assert 0 <= fold < 3 and np.bincount(y).min() >= 3
    split = StratifiedKFold(3, shuffle=True, random_state=SEED)
    train, assess = list(split.split(np.zeros(len(y)), y))[fold]
    assert not np.intersect1d(train, assess).size and len(train) + len(assess) == len(y)
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def settings(n, k):
    shared = transfer.arms(n)['combined']
    candidate = transfer.rate(n, shared['num_leaves'])
    if k >= 10:
        candidate = min(.1, candidate)
    result = dict(control=shared)
    if candidate != .1:
        result['adaptive'] = dict(shared, learning_rate=candidate)
    return result


def config(params, rounds):
    if rounds is None:
        return params.copy()
    assert 1 <= rounds <= 100
    return dict(params, n_estimators=rounds, use_eval_set=False)


def inspect_model(text, params, k, actual, rows):
    canonical = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    assert int(canonical['num_threads']) == 8
    assert int(canonical['num_leaves']) == params['num_leaves']
    assert float(canonical['learning_rate']) == params['learning_rate']
    assert int(canonical['bagging_freq']) == 1 and float(canonical['bagging_fraction']) == .85
    assert int(canonical['min_data_in_leaf']) == 20
    assert int(canonical['early_stopping_round']) == (0 if 'n_estimators' in params else 30)
    assert 1 <= actual <= int(canonical['num_iterations']) == params.get('n_estimators', 100)
    trees = actual * (1 if k == 2 else k)
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(trees))
    sizes = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    assert len(sizes) == trees and 1 <= min(sizes) <= max(sizes) <= params['num_leaves']
    roots = [int(x) for x in re.findall(r'^internal_count=(\d+)', text, re.M)]
    assert len(roots) == sum(size > 1 for size in sizes) and 0 < min(roots) <= max(roots) < rows
    return {key: value for key, value in canonical.items()
            if key not in ('learning_rate', 'num_iterations', 'early_stopping_round')}


def fit(x, y, train, assess, name, params, folder, deadline, test=None):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    set_random_seed(base.SEED)
    node = PipelineNode('lgbm')
    node.parameters = params.copy()
    pipeline = Pipeline(node)
    inputs = dataset(x, train, y)
    original = LGBMClassifier.fit
    calls = []

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        assert len(ev) <= 1
        calls.append([base.fingerprint(X, y), base.fingerprint(*ev[0]) if ev else [0, None]])
        return original(model, X, y, **kwargs)

    cap = min(324., deadline - time.monotonic())
    if cap < 1:
        raise TimeoutError('No remaining fit budget')
    with patch.object(LGBMClassifier, 'fit', observe):
        pipeline.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=cap))
    split, = calls
    fitted = node.fitted_operation.model
    assert np.array_equal(fitted.classes_, np.unique(y[train]))
    k = len(fitted.classes_)
    booster = fitted.booster_
    rounds = booster.current_iteration()
    text = booster.model_to_string(num_iteration=-1)
    inspect_model(text, params, k, rounds, split[0][0])
    with gzip.open(folder / f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
        stream.write(text)
    del text
    if 'n_estimators' not in params:
        key = 'binary_logloss' if k == 2 else 'multi_logloss'
        save(folder / f'{name}-curve.json', list(map(float, fitted.evals_result_['valid_0'][key])))
    prediction = pipeline.predict(dataset(x, assess), output_mode='full_probs')
    assert np.array_equal(prediction.idx, assess)
    p = valid(prediction.predict, len(assess), k)
    np.savez(folder / f'{name}.npz', idx=assess, p=p)
    export = None
    if test is not None:
        idx = np.arange(len(test))
        out = pipeline.predict(dataset(test, idx), output_mode='full_probs')
        assert np.array_equal(out.idx, idx)
        export = valid(out.predict, len(idx), k)
    save(folder / f'{name}.json', dict(seed=base.SEED, split=split, params=params, cap=cap,
                                      classes=fitted.classes_.tolist(), rounds=rounds,
                                      seconds=time.monotonic() - start))
    return rounds, export


def experiment(x, y, test, folder, fold):
    started = time.monotonic()
    assert len(x) == len(y) and np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    train, assess = partition(y, fold)
    cfg = settings(len(train), len(np.unique(y)))
    np.savez(folder / 'partition.npz', train=train, assess=assess, y=y)
    with base.threadpool_limits(limits=8):
        for name, params in cfg.items():
            horizon, _ = fit(x, y, train, assess, name, params, folder, started + 3240)
            gc.collect()
            _, primary = fit(x, y, train, assess, name + '_refit', config(params, horizon),
                             folder, started + 3240, test if name == list(cfg)[-1] else None)
            gc.collect()
    assert primary is not None
    np.savez(folder / 'predictions.npz', primary=primary)
    elapsed = time.monotonic() - started
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def audit(folder, fold):
    with np.load(folder / 'partition.npz') as data:
        y = data['y']
        train, assess = partition(y, fold)
        assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
    k = len(np.unique(y))
    cfg = settings(len(train), k)
    cells, splits = {}, {}
    common = None
    for arm, params in cfg.items():
        horizon = None
        for suffix in ('', '_refit'):
            name = arm + suffix
            rec = json.loads((folder / f'{name}.json').read_text())
            expected = config(params, horizon)
            assert rec['params'] == expected and rec['seed'] == base.SEED
            assert 0 < rec['cap'] <= 324 and rec['seconds'] > 0 and rec['classes'] == list(range(k))
            fit_rows, ev = rec['split']
            assert fit_rows[0] + ev[0] == len(train) and fit_rows[0] > 0
            assert splits.setdefault(suffix, rec['split']) == rec['split']
            rounds = rec['rounds']
            if horizon is None:
                assert ev[0] > 0
                curve = json.loads((folder / f'{name}-curve.json').read_text())
                assert rounds <= len(curve) <= 100 and np.isfinite(curve).all()
                paid = len(curve)
            else:
                assert ev == [0, None] and rounds <= horizon
                paid = horizon
            with gzip.open(folder / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
                canonical = inspect_model(model.read(), expected, k, rounds, fit_rows[0])
            if common is None:
                common = canonical
            assert common == canonical
            with np.load(folder / f'{name}.npz') as data:
                assert np.array_equal(data['idx'], assess)
                p = valid(data['p'], len(assess), k)
            cells[name] = dict(loss=transfer.validation_loss(p, y[assess]), rounds=rounds,
                               budget=paid, seconds=rec['seconds'], rate=params['learning_rate'])
            horizon = rounds
    assert sum(c['seconds'] for c in cells.values()) <= json.loads(
        (folder / 'duration.json').read_text())['seconds'] <= 3240
    return dict(n=len(train), k=k, assess=len(assess), cells=cells, splits=splits)


def run(dataset, config):
    fold = int(config.framework_params['_assessment_fold'])
    with patch.object(base, 'experiment', lambda *args: experiment(*args, fold)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
