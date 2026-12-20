"""H60. Fixed single-model comparisons with TRAIN-only selection and calibration."""
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from stack_capacity import BASE, dataset, loss, save, splits, valid

SEED = 104730
DEFAULT_L2 = dict(catboost=.01, lgbm=0., xgboost=1.)
PARAM = dict(catboost='l2_leaf_reg', lgbm='reg_lambda', xgboost='lambda')
MODELS = BASE + tuple(name+'_l2' for name in BASE)


def spec(name, rounds=None):
    family = name.split('_')[0]
    assert name in MODELS
    params = {PARAM[family]: 3} if name.endswith('_l2') else {}
    if rounds is not None:
        assert 0 < rounds <= (3000 if family == 'catboost' else 100)
        params['num_trees' if family == 'catboost' else 'n_estimators'] = rounds
        params['use_eval_set'] = False
    return family, params


def calibrate(p, slope):
    if slope == 1.:
        return p
    return softmax(np.log(np.clip(p.astype(float), 1e-15, 1))*slope, axis=1)


def choose(y, oof, histories):
    k = len(np.unique(y))
    scores = {name: loss(y, valid(oof[name], len(y), k)) for name in MODELS}
    default = min(BASE, key=scores.get)
    selected = min(MODELS, key=scores.get)
    assert len(histories[selected]) == 3
    horizon = int(round(np.mean(histories[selected])))
    spec(selected, horizon)
    slope = 1.
    if k > 2:
        result = minimize_scalar(lambda x: loss(y, calibrate(oof[selected], x)),
                                 bounds=(.5, 2.), method='bounded', options={'xatol': 1e-5})
        assert result.success
        if result.fun < scores[selected]:
            slope = float(result.x)
    return dict(default=default, selected=selected, scores=scores, rounds=horizon, slope=slope)


def fitted_parameters(model, family):
    if family == 'catboost':
        return model.tree_count_, model.get_all_params()['l2_leaf_reg']
    if family == 'lgbm':
        return model.booster_.current_iteration(), model.booster_.params.get('reg_lambda') or 0.
    booster = model.get_booster()
    # Native XGBoost keeps patience rounds beyond its prediction horizon.
    rounds = getattr(model, 'best_iteration', None)
    rounds = booster.num_boosted_rounds() if rounds is None else rounds+1
    config = json.loads(booster.save_config())['learner']['gradient_booster']

    def values(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == 'reg_lambda':
                    yield float(value)
                else:
                    yield from values(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from values(value)

    penalty, = set(values(config))
    return rounds, penalty


def check_record(rec, name, size, horizon):
    family, params = spec(name, horizon)
    assert rec['name'] == name and rec['params'] == params and rec['rows'] == size
    assert rec['jobs'] == 8 and 0 < rec['fit_rows'] <= size
    assert rec['fit_rows']+rec['eval_rows'] == size
    assert 0 < rec['rounds'] <= (3000 if family == 'catboost' else 100)
    assert np.isclose(rec['l2'], 3 if params.get(PARAM[family]) else DEFAULT_L2[family])
    if horizon is not None:
        assert rec['eval_rows'] == 0 and rec['rounds'] <= horizon


def fit_one(x, y, train, predict_x, idx, name, dest, deadline, horizon=None, smoke=False):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    family, params = spec(name, horizon)
    cls = dict(catboost=CatBoostClassifier, lgbm=LGBMClassifier, xgboost=XGBClassifier)[family]
    original = cls.fit
    calls = []

    def observe(model, *args, **kwargs):
        def count(data):
            return data.num_row() if hasattr(data, 'num_row') else data.shape[0]
        data = kwargs['X'] if 'X' in kwargs else args[0]
        ev = kwargs.get('eval_set')
        if isinstance(ev, list):
            ev = ev[0]
        if isinstance(ev, tuple):
            ev = ev[0]
        calls.append((count(data), count(ev) if ev is not None else 0))
        return original(model, *args, **kwargs)

    set_random_seed(SEED)
    started = time.monotonic()
    node = PipelineNode(family)
    node.parameters = (dict(params, num_trees=12) if smoke and family == 'catboost'
                       and horizon is None else params.copy())
    pipe = Pipeline(node)
    inputs = dataset(x, train, y)
    available = min(324., deadline-time.monotonic())
    if available < 1:
        raise TimeoutError('No remaining H60 fit time')
    with patch.object(cls, 'fit', observe):
        pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=available))
    (rows, ev), = calls
    fitted = node.fitted_operation.model
    assert np.array_equal(np.ravel(fitted.classes_), np.arange(len(np.unique(y))))
    rounds, l2 = fitted_parameters(fitted, family)
    result = pipe.predict(dataset(predict_x, idx), output_mode='full_probs')
    assert np.array_equal(result.idx, idx)
    p = valid(result.predict, len(idx), len(np.unique(y)))
    record = dict(name=name, params=params, graph=node.descriptive_id, jobs=8,
                  fit_rows=int(rows), eval_rows=int(ev), rows=len(train), rounds=int(rounds),
                  l2=float(l2), cap=available, seconds=time.monotonic()-started)
    check_record(record, name, len(train), horizon)
    np.savez(dest.with_suffix('.npz'), idx=idx, p=p)
    save(dest.with_suffix('.json'), record)
    return p, record


def reconstruct(folder, y):
    histories, oof = {}, {}
    for name in MODELS:
        histories[name] = []
        seen = np.zeros(len(y), dtype=int)
        out = np.empty((len(y), len(np.unique(y))))
        for i, (train, idx) in enumerate(splits(y)):
            path = folder/f'{name}-{i}'
            rec = json.loads(path.with_suffix('.json').read_text())
            check_record(rec, name, len(train), None)
            histories[name].append(rec['rounds'])
            with np.load(path.with_suffix('.npz')) as f:
                assert np.array_equal(f['idx'], idx)
                out[idx] = valid(f['p'], len(idx), out.shape[1])
            seen[idx] += 1
        assert np.all(seen == 1)
        oof[name] = out
    return choose(y, oof, histories)


def experiment(x, y, test, folder, smoke=False):
    start = time.monotonic()
    assert np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    with threadpool_limits(limits=8):
        for i, (train, val) in enumerate(splits(y)):
            for name in MODELS:
                fit_one(x, y, train, x, val, name, folder/f'{name}-{i}', start+3240, smoke=smoke)
            gc.collect()
        choice = reconstruct(folder, y)
        save(folder/'selection.json', choice)
        for name in MODELS+('refit',):
            key = choice['selected'] if name == 'refit' else name
            horizon = choice['rounds'] if name == 'refit' else None
            p, _ = fit_one(x, y, np.arange(len(y)), test, np.arange(len(test)), key,
                           folder/f'{name}-full', start+3240, horizon, smoke)
            if name == choice['selected']:
                selected = p
            gc.collect()
    np.savez(folder/'predictions.npz', primary=selected, calibrated=calibrate(selected, choice['slope']))
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed))
    return selected, elapsed


def audit(folder):
    y = np.load(folder/'train.npy')
    choice = reconstruct(folder, y)
    stored = json.loads((folder/'selection.json').read_text())
    assert all(choice[k] == stored[k] for k in ('selected', 'default', 'rounds'))
    assert abs(choice['slope']-stored['slope']) < 1e-6
    for key in MODELS:
        assert abs(stored['scores'][key]-choice['scores'][key]) < 1e-10
    assert 0 < json.loads((folder/'duration.json').read_text())['seconds'] <= 3240
    truth = np.load(folder/'truth.npy')
    scores, rounds = {}, {}
    for name in MODELS+('refit',):
        path = folder/f'{name}-full'
        rec = json.loads(path.with_suffix('.json').read_text())
        key = stored['selected'] if name == 'refit' else name
        check_record(rec, key, len(y), stored['rounds'] if name == 'refit' else None)
        rounds[name] = rec['rounds']
        with np.load(path.with_suffix('.npz')) as f:
            assert np.array_equal(f['idx'], np.arange(len(truth)))
            p = valid(f['p'], len(truth), len(np.unique(y)))
        scores[name] = loss(truth, p)
        if name == stored['selected']:
            with np.load(folder/'predictions.npz') as data:
                assert np.array_equal(data['primary'], p)
                calibrated = valid(data['calibrated'], len(truth), p.shape[1])
                np.testing.assert_allclose(calibrated, calibrate(p, stored['slope']), atol=1e-9)
                scores['calibrated'] = loss(truth, calibrated)
    scores.update(default=scores[stored['default']], primary=scores[stored['selected']])
    return dict(metric='1-auc' if len(np.unique(y)) == 2 else 'logloss', scores=scores,
                choice=stored, rounds=rounds, horizon_reached=rounds['refit'] == stored['rounds'])


def run(dataset, config):
    from frameworks.shared.callee import result
    assert config.cores == 8 and config.max_runtime_seconds == 3600 and int(config.seed) == SEED
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder = Path(config.framework_params['_capacity_dir'])
    p, elapsed = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                            dataset.test.X, folder)
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=elapsed, predict_duration=0.)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
