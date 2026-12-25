"""Cold one-pilot row selection with a fixed H129 leaf budget."""
from datetime import timedelta
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import leaf_schedule as base
from stack_capacity import dataset, save, valid


OPTIONS = dict(support=dict(bagging_freq=1, bagging_fraction=.85),
               goss=dict(bagging_freq=0, bagging_fraction=1., data_sample_strategy='goss',
                         top_rate=.2, other_rate=.1),
               uniform=dict(bagging_freq=1, bagging_fraction=.3))


def partition(y):
    idx = np.arange(len(y))
    prior, held = next(StratifiedKFold(5, shuffle=True, random_state=104922).split(idx, y))
    parts = StratifiedKFold(16, shuffle=True, random_state=104929).split(prior, y[prior])
    old = prior[next(parts)[1]]
    assess = prior[next(parts)[1]]
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(np.r_[held, old], assess).size
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def params(arm):
    return dict(learning_rate=.1, num_leaves=34, use_eval_set=True, fit_time_limit=81.,
                n_estimators=100, **OPTIONS[arm])


def experiment(x, y, test, folder, arm):
    from fedot.api.experimental.adaptive_lightgbm import _pilot
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    started = time.monotonic()
    train, assess = partition(y)
    np.savez(folder/'partition.npz', y=y, train=train, assess=assess)
    k = len(np.unique(y))
    set_random_seed(104732)
    inputs = dataset(x, train, y)
    calls = []
    original = LGBMClassifier.fit

    def observe(model, X, y, **kwargs):
        ev, = kwargs['eval_set']
        calls.append([base.fingerprint(X, y), base.fingerprint(*ev)])
        return original(model, X, y, **kwargs)

    with threadpool_limits(limits=8), patch.object(LGBMClassifier, 'fit', observe):
        node = PipelineNode('lgbm')
        node.parameters = params(arm)
        pipe = Pipeline(node)
        t = time.monotonic()
        pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=324))
        elapsed = time.monotonic()-t
        model = node.fitted_operation.model
        assert np.array_equal(model.classes_, np.arange(k)) and len(calls) == 1 and 0 < elapsed <= 324
        pilot = _pilot(model, .1, k)
        save(folder/'pilot.json', dict(arm=arm, split=calls[0], fit=elapsed, rounds=pilot.rounds,
             curve=model.evals_result_, best=int(model.best_iteration_), scores=model.best_score_,
             loss=pilot.loss, params=params(arm)))
        with gzip.open(folder/'pilot.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))
        for tag, frame, idx in [('assessment', x, assess), ('predictions', test, np.arange(len(test)))]:
            out = pipe.predict(dataset(frame, idx), output_mode='full_probs')
            assert np.array_equal(out.idx, idx)
            p = valid(out.predict, len(idx), k)
            np.savez(folder/(tag+'.npz'), primary=p, idx=idx)
    total = time.monotonic()-started
    assert total <= 3240
    save(folder/'duration.json', dict(seconds=total))
    return p, total


def tree_check(text, arm, n, k, rounds):
    actual = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    assert actual['data_sample_strategy'] == ('goss' if arm == 'goss' else 'bagging')
    for key, value in dict(num_threads=8, num_iterations=100, early_stopping_round=30,
                           num_leaves=34, learning_rate=.1, min_data_in_leaf=20, **OPTIONS[arm]).items():
        if key != 'data_sample_strategy':
            assert float(actual[key]) == value, key
    ids = list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M)))
    assert ids == list(range(k*rounds))
    counts = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    roots = iter(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
    assert len(counts) == k*rounds and 1 <= min(counts) <= max(counts) <= 34
    rows = np.array([next(roots) if c > 1 else 0 for c in counts]).reshape(rounds, k)
    assert next(roots, None) is None and rows.max() <= n
    sampled = rows[10:] if arm == 'goss' else rows
    if arm == 'goss':
        assert np.all((rows[:10] == 0) | (rows[:10] == n))
    used = sampled[sampled > 0]
    fraction = float(np.median(used)/n) if len(used) else None
    return fraction


def audit(folder, arm):
    with np.load(folder/'partition.npz') as data:
        y = data['y']
        train, assess = partition(y)
        assert np.array_equal(train, data['train']) and np.array_equal(assess, data['assess'])
    n, k = len(train), len(np.unique(y))
    rec = json.loads((folder/'pilot.json').read_text())
    assert rec['params'] == params(arm) and rec['arm'] == arm and 0 < rec['fit'] <= 324
    assert rec['fit'] <= json.loads((folder/'duration.json').read_text())['seconds'] <= 3240
    fit, ev = rec['split']
    assert fit[0] + ev[0] == n and fit[0] > 0 and ev[0] > 0
    with np.load(folder/'assessment.npz') as data:
        assert np.array_equal(data['idx'], assess)
        p = valid(data['primary'], len(assess), k)
        loss = float(-np.log(np.clip(p[np.arange(len(assess)), y[assess]], 1e-15, 1)).mean())
    it = rec['rounds']
    curve = rec['curve']['valid_0']['multi_logloss']
    assert 1 <= len(curve) <= 100 and np.isfinite(curve).all() and 1 <= it <= 100
    stopped = it == len(curve)+1
    if stopped:
        assert it == rec['best'] and rec['scores']['valid_0']['multi_logloss'] == rec['loss']
    else:
        assert it <= len(curve) and curve[it-1] == rec['loss']
    with gzip.open(folder/'pilot.txt.gz', 'rt', encoding='utf8') as stream:
        fraction = tree_check(stream.read(), arm, fit[0], k, it)
    return dict(n=n, k=k, fit=rec['fit'], rounds=it, loss=loss, split=rec['split'], stopped=stopped,
                fraction=fraction, assessment_sha=base.fingerprint(assess.reshape(-1, 1), y[assess]))


def run(dataset, config):
    arm = config.framework_params.get('_sampling_arm', 'goss')
    with patch.object(base, 'experiment', lambda *args: experiment(*args, arm=arm)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
