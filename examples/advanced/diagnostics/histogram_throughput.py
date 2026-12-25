"""H127 and H128. Measure histogram and column costs across the H106 procedure."""
import gc
import gzip
import json
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import support_transfer as prior
from stack_capacity import save, valid

nested = prior.nested


def split(y):
    parts = list(StratifiedKFold(5, shuffle=True, random_state=104890).split(np.zeros(len(y)), y))
    train, assess = parts[3]
    for _, earlier in parts[:3]:
        assert not np.intersect1d(earlier, assess).size
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


OPTIONS = {'plain': {}, 'bins': {'max_bin': 63}, 'columns': {'feature_fraction': .9}}


def order(fold):
    shift = [0, 4, 9].index(fold)
    arms = list(OPTIONS)
    return arms[shift:]+arms[:shift]


def config(n, k, arm):
    return {key: dict(value, **OPTIONS[arm]) for key, value in prior.leaf.BASE_SETTINGS(n, k).items()}


def model_check(text, params, k, actual, rows):
    canonical = prior.leaf.inspect(text, params, k, actual, rows)
    assert int(canonical.pop('max_bin')) == params.get('max_bin', 255)
    assert float(canonical.pop('feature_fraction')) == params.get('feature_fraction', 1.)
    return canonical


def choose(first, alternate, fit):
    default = fit(first)
    if alternate is None:
        return first, default[0]
    faster = alternate['learning_rate'] > .1
    if faster == (default[0] == 100):
        trial = fit(alternate)
        if trial[1] < default[1]:
            return alternate, trial[0]
    return first, default[0]


def experiment(x, y, test, folder, fold=0):
    from fedot.api.experimental.adaptive_lightgbm import _pilot
    from lightgbm import LGBMClassifier
    from fedot.core.pipelines.pipeline import Pipeline

    start = time.monotonic()
    train, assess = split(y)
    np.savez(folder/'partition.npz', y=y, train=train, assess=assess)
    decisions, times = {}, []
    original_fit = Pipeline.fit

    def timed(pipe, *args, **kwargs):
        begin = time.monotonic()
        value = original_fit(pipe, *args, **kwargs)
        times.append(time.monotonic()-begin)
        return value

    with (nested.base.threadpool_limits(limits=8), patch.object(nested, 'inspect_model', model_check),
          patch.object(Pipeline, 'fit', timed)):
        for arm in order(fold):
            cfg = config(len(train), len(np.unique(y)), arm)

            def fit(params):
                key = arm + ('_initial' if params['learning_rate'] == .1 else '_extra')
                original = LGBMClassifier.fit
                retained = []

                def observe(model, *args, **kwargs):
                    result = original(model, *args, **kwargs)
                    pilot = _pilot(model, params['learning_rate'], len(np.unique(y)))
                    retained.append(dict(rounds=pilot.rounds, loss=pilot.loss, evaluated=pilot.evaluated,
                                         best=int(model.best_iteration_), scores=model.best_score_))
                    return result

                with patch.object(LGBMClassifier, 'fit', observe):
                    it, _ = nested.fit(x, y, train, assess, key, params, folder, start+3240)
                observation, = retained
                assert observation['rounds'] == it
                save(folder/f'{key}-endpoint.json', observation)
                gc.collect()
                return it, observation['loss']

            selected, horizon = choose(cfg['control'], cfg.get('adaptive'), fit)
            decisions[arm] = [selected['learning_rate'], horizon]
            save(folder/f'{arm}-choice.json', decisions[arm])
            _, exported = nested.fit(x, y, train, assess, arm+'_refit', nested.config(selected, horizon),
                                      folder, start+3240, test if arm == 'plain' else None)
            if arm == 'plain':
                primary = exported
                np.savez(folder/'predictions.npz', primary=primary)
            gc.collect()
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed, times=times, order=order(fold)))
    return primary, elapsed


def audit(folder, fold=0):
    metadata = json.loads((folder/'duration.json').read_text())
    assert metadata['order'] == order(fold)
    with np.load(folder/'partition.npz') as data:
        y = data['y']
        train, assess = split(y)
        assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
    k = len(np.unique(y))
    splits, canonical, costs, summary = {}, [], [], {}

    def inspect(name, params, horizon=None):
        rec = json.loads((folder/f'{name}.json').read_text())
        assert rec['params'] == params and rec['seed'] == 104732 and 0 < rec['cap'] <= 324
        assert rec['classes'] == list(range(k)) and rec['seconds'] > 0
        costs.append(rec['seconds'])
        assert splits.setdefault(bool(horizon), rec['split']) == rec['split']
        fit, ev = rec['split']
        assert fit[0] > 0 and fit[0]+ev[0] == len(train)
        it = rec['rounds']
        with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            actual = model_check(model.read(), params, k, it, fit[0])
        if canonical:
            assert canonical[0] == actual
        else:
            canonical.append(actual)
        with np.load(folder/f'{name}.npz') as data:
            assert np.array_equal(data['idx'], assess)
            p = valid(data['p'], len(assess), k)
        if horizon:
            assert ev == [0, None] and it <= horizon
            return dict(loss=nested.transfer.validation_loss(p, y[assess]), actual=it)
        values = json.loads((folder/f'{name}-curve.json').read_text())
        end = json.loads((folder/f'{name}-endpoint.json').read_text())
        assert ev[0] > 0 and 1 <= len(values) <= 100 and np.isfinite(values).all()
        assert end['rounds'] == it and end['evaluated'] == max(len(values), it)
        if it <= len(values):
            assert end['loss'] == values[it-1]
        else:
            assert it == len(values)+1 == end['best']
            assert end['scores']['valid_0']['multi_logloss' if k > 2 else 'binary_logloss'] == end['loss']
        assert np.isfinite(end['loss']) and end['loss'] >= 0
        return dict(rounds=it, validation=end['loss'], budget=end['evaluated'])

    for arm in order(fold):
        index = len(costs)
        cfg = config(len(train), k, arm)
        first = inspect(arm+'_initial', cfg['control'])
        best, selected = first, cfg['control']
        alt = cfg.get('adaptive')
        extra = None
        if alt and ((alt['learning_rate'] < .1 and first['rounds'] < 100) or
                    (alt['learning_rate'] > .1 and first['rounds'] == 100)):
            extra = inspect(arm+'_extra', alt)
            if extra['validation'] < first['validation']:
                best, selected = extra, alt
        else:
            assert not (folder/f'{arm}_extra.json').exists()
        it, rate = best['rounds'], selected['learning_rate']
        assert json.loads((folder/f'{arm}-choice.json').read_text()) == [rate, it]
        final = inspect(arm+'_refit', nested.config(selected, it), it)
        summary[arm] = dict(fit=sum(metadata['times'][index:len(costs)]), initial=first, extra=extra, rate=rate, horizon=it, **final)
    seconds = metadata['seconds']
    assert len(metadata['times']) == len(costs)
    assert all(0 < t <= min(c, 324) for t, c in zip(metadata['times'], costs))
    assert sum(costs) <= seconds <= 3240
    return dict(n=len(train), k=k, assess=len(assess), fits=len(costs), results=summary)


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
