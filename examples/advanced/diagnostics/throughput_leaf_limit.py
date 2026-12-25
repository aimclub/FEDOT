"""H122 and H123. Class support per leaf and native time stops on TRAIN."""
from datetime import timedelta
import gc
import gzip
import json
import math
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import leaf_schedule as base
from stack_capacity import dataset, save, valid


def limits(n, k):
    assert n > 0 and k >= 2
    original = base.arms(n)['schedule']['num_leaves']
    # Pilot development share, row subsample and native minimum leaf size.
    bound = max(2, (n*80*85)//(10000*20*k))
    return dict(control=original, support=min(original, bound))


def partition(y):
    train, assess = next(StratifiedKFold(5, shuffle=True, random_state=104922).split(np.zeros(len(y)), y))
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def params(leaves, horizon):
    return dict(num_leaves=leaves, learning_rate=.1, bagging_freq=1, bagging_fraction=.85,
                n_estimators=horizon or 100, use_eval_set=horizon is None, fit_time_limit=81.)


def experiment(x, y, test, folder, fold=0):
    from fedot.api.experimental.adaptive_lightgbm import _pilot, proposed_rate
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    train, assess = partition(y)
    np.savez(folder/'partition.npz', y=y, train=train, assess=assess)
    k = len(np.unique(y))
    assert k < 100 or proposed_rate(len(train), k) == .1

    def fit(name, leaves, horizon):
        assert time.monotonic()-start <= 3240-324
        set_random_seed(104732)
        node = PipelineNode('lgbm')
        node.parameters = params(leaves, horizon)
        pipe = Pipeline(node)
        inputs = dataset(x, train, y)
        original = LGBMClassifier.fit
        calls = []

        def observe(model, X, y, **kwargs):
            ev = kwargs.get('eval_set') or []
            calls.append([base.fingerprint(X, y), base.fingerprint(*ev[0]) if ev else [0, None]])
            return original(model, X, y, **kwargs)

        with patch.object(LGBMClassifier, 'fit', observe):
            t = time.monotonic()
            pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=324))
            elapsed = time.monotonic()-t
        assert elapsed <= 324 and len(calls) == 1
        model = node.fitted_operation.model
        assert np.array_equal(model.classes_, np.arange(k))
        it = model.booster_.current_iteration()
        info = dict(rounds=it, seconds=elapsed, split=calls[0], curve=model.evals_result_,
                    best=int(model.best_iteration_), scores=model.best_score_, params=params(leaves, horizon))
        if horizon is None:
            decision = _pilot(model, .1, k)
            info['loss'] = decision.loss
            info['evaluated'] = decision.evaluated
        save(folder/f'{name}.json', info)
        with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))
        out = pipe.predict(dataset(x, assess), output_mode='full_probs')
        assert np.array_equal(out.idx, assess)
        np.savez(folder/f'{name}.npz', idx=assess, p=valid(out.predict, len(assess), k))
        if name == 'control_refit':
            idx = np.arange(len(test))
            result = pipe.predict(dataset(test, idx), output_mode='full_probs')
            assert np.array_equal(result.idx, idx)
            np.savez(folder/'predictions.npz', primary=valid(result.predict, len(test), k))
        return it

    order = ['control', 'support']
    if fold % 2:
        order.reverse()
    with threadpool_limits(limits=8):
        for arm in order:
            leaves = limits(len(train), k)[arm]
            horizon = fit(arm, leaves, None)
            gc.collect()
            fit(arm+'_refit', leaves, horizon)
            gc.collect()
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed, order=order))
    with np.load(folder/'predictions.npz') as data:
        return data['primary'], elapsed


def audit(folder):
    from audit_integrated_h106 import inspect
    with np.load(folder/'partition.npz') as data:
        y = data['y']
        train, assess = partition(y)
        assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
    n, k = len(train), len(np.unique(y))
    assert not np.intersect1d(train, assess).size
    meta = json.loads((folder/'duration.json').read_text())
    assert sorted(meta['order']) == ['control', 'support']
    cells, splits = {}, {}
    for arm, leaves in limits(n, k).items():
        horizon = None
        for suffix in ['', '_refit']:
            name = arm+suffix
            rec = json.loads((folder/f'{name}.json').read_text())
            assert rec['params'] == params(leaves, horizon)
            assert splits.setdefault(suffix, rec['split']) == rec['split']
            fit, ev = rec['split']
            assert fit[0]+ev[0] == n and fit[0] > 0 and 0 < rec['seconds'] <= 324
            it = rec['rounds']
            with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
                inspect(model.read(), k, fit[0], it, leaves, .1, True, horizon)
            with np.load(folder/f'{name}.npz') as data:
                assert np.array_equal(data['idx'], assess)
                p = valid(data['p'], len(assess), k)
                loss = float(-np.log(np.clip(p[np.arange(len(assess)), y[assess]], 1e-15, 1.)).mean())
            assert math.isfinite(loss) and loss > 0
            values = dict(loss=loss, it=it, seconds=rec['seconds'], leaves=leaves)
            if horizon is None:
                key = 'multi_logloss' if k > 2 else 'binary_logloss'
                curve = rec['curve']['valid_0'][key]
                assert ev[0] > 0 and np.isfinite(curve).all() and 1 <= len(curve) <= 100
                assert rec['evaluated'] == max(it, len(curve))
                stopped = it == len(curve)+1
                if stopped:
                    assert rec['best'] == it and rec['scores']['valid_0'][key] == rec['loss']
                else:
                    assert it <= len(curve) and rec['loss'] == curve[it-1]
                values.update(stopped=stopped, evaluated=rec['evaluated'])
                horizon = it
            else:
                assert ev == [0, None] and not rec['curve'] and it <= horizon
            cells[name] = values
    assert sum(c['seconds'] for c in cells.values()) <= meta['seconds'] <= 3240
    return dict(n=n, k=k, cells=cells, order=meta['order'], assess=len(assess))


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
