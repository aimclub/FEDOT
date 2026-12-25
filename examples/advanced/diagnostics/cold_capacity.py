"""Cold-process comparison of two ways to spend one native allowance."""
from datetime import timedelta
import hashlib
import gzip
import json
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import leaf_schedule as base
from stack_capacity import dataset, save, valid


def partition(y):
    idx = np.arange(len(y))
    prior, held = next(StratifiedKFold(5, shuffle=True, random_state=104922).split(idx, y))
    _, sub = next(StratifiedKFold(16, shuffle=True, random_state=104929).split(prior, y[prior]))
    assess = prior[sub]
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(held, assess).size and np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def leaves(n, k):
    return min(base.arms(n)['schedule']['num_leaves'], max(2, n*68//(100*20*k)))


def experiment(x, y, test, folder, arm):
    from fedot.api.experimental.adaptive_lightgbm import fit_adaptive_lightgbm, _pilot
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    started = time.monotonic()
    idx, assess = partition(y)
    np.savez(folder/'partition.npz', y=y, train=idx, assess=assess)
    k = len(np.unique(y))
    set_random_seed(104732)
    inputs = dataset(x, idx, y)
    calls, times, names = [], [], []
    original = LGBMClassifier.fit
    inner_fit = Pipeline.fit

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        calls.append([base.fingerprint(X, y), base.fingerprint(*ev[0]) if ev else [0, None]])
        return original(model, X, y, **kwargs)

    def timed(pipe, *args, **kwargs):
        t = time.monotonic()
        result = inner_fit(pipe, *args, **kwargs)
        times.append(time.monotonic()-t)
        return result

    def record(name, pipe):
        names.append(name)
        model = pipe.root_node.fitted_operation.model
        assert np.array_equal(model.classes_, np.arange(k))
        assert len(names) == len(calls) == len(times) and 0 < times[-1] <= 324
        rec = dict(seconds=times[-1], split=calls[-1], rounds=model.booster_.current_iteration(),
                   curve=model.evals_result_, best=int(model.best_iteration_), scores=model.best_score_)
        if calls[-1][1][0]:
            rec['loss'] = _pilot(model, float(model.learning_rate), k).loss
        save(folder/f'{name}.json', rec)
        with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))

    with threadpool_limits(limits=8), patch.object(Pipeline, 'fit', timed), patch.object(LGBMClassifier, 'fit', observe):
        if arm == 'integrated':
            fit = fit_adaptive_lightgbm(inputs, n_jobs=8, seed=104732, timeout=3240-(time.monotonic()-started),
                                        on_fit=record)
            pipe = fit.pipeline
            rate = fit.selected.rate
        else:
            assert arm in ('native', 'support', 'direct')
            node = PipelineNode('lgbm')
            params = dict(fit_time_limit=81.)
            if arm != 'native':
                params.update(num_leaves=leaves(len(idx), k), learning_rate=.1, bagging_freq=1,
                              bagging_fraction=.85, use_eval_set=arm != 'direct', n_estimators=100)
            node.parameters = params
            pipe = Pipeline(node)
            pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=324))
            record(arm, pipe)
            rate = .1
        for tag, frame, rows in [('assessment', x, assess), ('predictions', test, np.arange(len(test)))]:
            out = pipe.predict(dataset(frame, rows), output_mode='full_probs')
            assert np.array_equal(out.idx, rows)
            p = valid(out.predict, len(rows), k)
            np.savez(folder/f'{tag}.npz', primary=p, idx=rows)
    elapsed = time.monotonic()-started
    assert elapsed <= 3240
    save(folder/'duration.json', dict(arm=arm, names=names, rate=rate, seconds=elapsed))
    return p, elapsed


def audit(folder, arm):
    from audit_integrated_h106 import inspect
    with np.load(folder/'partition.npz') as data:
        y = data['y']
        train, assess = partition(y)
        assert np.array_equal(train, data['train']) and np.array_equal(assess, data['assess'])
    n, k = len(train), len(np.unique(y))
    with np.load(folder/'assessment.npz') as data:
        assert np.array_equal(data['idx'], assess)
        p = valid(data['primary'], len(assess), k)
        loss = float(-np.log(np.clip(p[np.arange(len(assess)), y[assess]], 1e-15, 1)).mean())
    duration = json.loads((folder/'duration.json').read_text())
    assert duration['arm'] == arm and duration['seconds'] <= 3240
    splits, records = {}, {}
    bound = 31 if arm == 'native' else leaves(n, k)
    if arm == 'integrated':
        bound = base.arms(n)['schedule']['num_leaves']

    def step(name, rate, horizon=None):
        d = json.loads((folder/f'{name}.json').read_text())
        fit, ev = d['split']
        assert fit[0] + ev[0] == n and fit[0] > 0 and 0 < d['seconds'] <= 324
        key = 'full' if horizon else 'pilot'
        assert splits.setdefault(key, d['split']) == d['split']
        with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as stream:
            inspect(stream.read(), k, fit[0], d['rounds'], bound, rate, arm != 'native', horizon)
        stopped = False
        if not horizon:
            assert ev[0] > 0
            metric = 'multi_logloss' if k > 2 else 'binary_logloss'
            curve = d['curve']['valid_0'][metric]
            assert 0 < len(curve) <= 100 and np.isfinite(curve).all()
            stopped = d['rounds'] == len(curve)+1
            if stopped:
                assert d['best'] == d['rounds'] and d['scores']['valid_0'][metric] == d['loss']
            else:
                assert curve[d['rounds']-1] == d['loss']
        else:
            assert ev == [0, None] and not d['curve']
        records[name] = dict(seconds=d['seconds'], rounds=d['rounds'], stopped=stopped)
        return d

    rate = .1
    if arm == 'integrated':
        first = step('initial', .1)
        selected = first
        from rate_transfer import rate as schedule
        proposal = schedule(n, bound)
        if k >= 10:
            proposal = min(proposal, .1)
        if (proposal > .1 and first['rounds'] == 100) or (proposal < .1 and first['rounds'] < 100):
            second = step('proposal', proposal)
            if second['loss'] < first['loss']:
                rate, selected = proposal, second
        step('refit', rate, selected['rounds'])
    else:
        step(arm, .1, 100 if arm == 'direct' else None)
    assert duration['names'] == list(records) and duration['rate'] == rate
    elapsed = sum(d['seconds'] for d in records.values())
    assert elapsed <= duration['seconds']
    return dict(loss=loss, fit=elapsed, records=records, rate=rate, n=n, k=k, assess=len(assess), splits=splits,
                leaves=bound, split_sha=hashlib.sha256(y.tobytes()+assess.tobytes()).hexdigest())


def run(dataset, config):
    arm = config.framework_params.get('_capacity_arm', 'support')
    with patch.object(base, 'experiment', lambda *args: experiment(*args, arm=arm)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
