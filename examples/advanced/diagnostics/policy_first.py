"""H96-H98. Execute the chosen procedure before measuring the counterfactual."""
import gc
import gzip
import json
import re
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import support_transfer as prior
from stack_capacity import save, valid

nested = prior.nested


def split(y):
    splitter = StratifiedKFold(5, shuffle=True, random_state=104890)
    train, assess = list(splitter.split(np.zeros(len(y)), y))[1]
    assert not np.intersect1d(assess, prior.partition(y, 0)[1]).size
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def routes(counts):
    assert len(counts) >= 2 and min(counts) > 0
    skip = 85 * min(counts) >= 100000
    rare = len(counts) == 2 and 20 * min(counts) < sum(counts)
    high = len(counts) >= 10
    chosen = 'joint' if high else 'fixed' if skip else 'control'
    return dict(counts=counts, skip=skip, rare=rare, high=high, chosen=chosen)


def configurations(n, k):
    plain = prior.settings(n, k)['control']
    return dict(control=plain, joint=dict(plain, max_delta_step=1., path_smooth=20.))


def order(route):
    arms = [route['chosen'], 'control']
    if route['skip']:
        arms.append('fixed')
    if route['rare'] or route['high']:
        arms.append('joint')
    return list(dict.fromkeys(arms))


def experiment(x, y, test, folder):
    from fedot.core.pipelines.pipeline import Pipeline

    start = time.monotonic()
    train, assess = split(y)
    decision = routes(np.bincount(y[train]).tolist())
    save(folder / 'decision.json', decision)
    np.savez(folder / 'partition.npz', train=train, assess=assess, y=y)
    cfg = configurations(len(train), len(decision['counts']))
    inner_fit = Pipeline.fit
    times, aliases, full = {}, {}, {}

    def timed(pipe, *args, **kwargs):
        started = time.monotonic()
        result = inner_fit(pipe, *args, **kwargs)
        assert current not in times
        times[current] = time.monotonic() - started
        return result

    with nested.base.threadpool_limits(limits=8), patch.object(Pipeline, 'fit', timed), \
            patch.object(nested, 'inspect_model', prior.leaf.inspect):
        for arm in order(decision):
            if arm == 'fixed':
                horizon = 100
                method = 'control'
            else:
                method = arm
                current = arm
                horizon, _ = nested.fit(x, y, train, assess, current, cfg[arm], folder, start + 3240)
                gc.collect()
            current = arm + '_refit'
            key = method, horizon
            if key in full:
                assert arm != decision['chosen']
                aliases[current] = full[key]
                continue
            full[key] = current
            chosen = arm == decision['chosen']
            _, export = nested.fit(x, y, train, assess, current, nested.config(cfg[method], horizon),
                                   folder, start + 3240, test if chosen else None)
            if chosen:
                assert len(times) == (1 if arm == 'fixed' else 2)
                np.savez(folder / 'predictions.npz', primary=export)
                primary = export
            gc.collect()
    elapsed = time.monotonic() - start
    assert elapsed <= 3240
    save(folder / 'duration.json', dict(seconds=elapsed, times=times, aliases=aliases))
    return primary, elapsed


def audit(folder, reference):
    def read(name):
        return json.loads((folder / f'{name}.json').read_text())

    with np.load(folder / 'partition.npz') as data, np.load(reference / 'partition.npz') as old:
        y = data['y']
        train, assess = split(y)
        assert np.array_equal(y, old['y']) and np.array_equal(old['assess'], prior.partition(y, 0)[1])
        assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
        assert not np.intersect1d(assess, old['assess']).size
    k = len(np.unique(y))
    decision = routes(np.bincount(y[train]).tolist())
    assert read('decision') == decision
    duration = read('duration')
    times = duration['times']
    cfg = configurations(len(train), k)
    splits, cells, aliases, full = {}, {}, {}, {}
    canonical = None
    for arm in order(decision):
        method = 'control' if arm == 'fixed' else arm
        horizon = 100 if arm == 'fixed' else None
        for suffix in (['_refit'] if arm == 'fixed' else ['', '_refit']):
            name = arm + suffix
            if suffix:
                key = method, horizon
                if key in full:
                    assert not (folder / f'{name}.json').exists()
                    aliases[name] = full[key]
                    cells[name] = cells[full[key]]
                    continue
                full[key] = name
            rec = read(name)
            params = nested.config(cfg[method], horizon)
            assert rec['params'] == params and rec['seed'] == nested.base.SEED
            assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324
            assert 0 < times[name] <= rec['seconds']
            assert splits.setdefault(suffix, rec['split']) == rec['split']
            fit, ev = rec['split']
            assert fit[0] + ev[0] == len(train) and fit[0] > 0
            if suffix:
                assert ev == [0, None]
                budget = horizon
            else:
                curve = read(name + '-curve')
                assert ev[0] > 0 and np.isfinite(curve).all()
                budget = len(curve)
                horizon = rec['rounds']
            assert 1 <= rec['rounds'] <= budget <= 100
            with gzip.open(folder / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
                text = model.read()
            actual = prior.leaf.inspect(text, params, k, rec['rounds'], fit[0])
            if method == 'joint' and k == 2:
                values = re.findall(r'^leaf_value=(.*)$', text, re.M)[1:]
                assert all(abs(float(v)) <= .1 + 1e-9 for seq in values for v in seq.split())
            if canonical is None:
                canonical = actual
            assert canonical == actual
            with np.load(folder / f'{name}.npz') as data:
                assert np.array_equal(data['idx'], assess)
                p = valid(data['p'], len(assess), k)
            cells[name] = dict(loss=nested.transfer.validation_loss(p, y[assess]), rounds=rec['rounds'],
                               budget=budget, fit_seconds=times[name])
    assert aliases == duration['aliases'] and list(times) == [name for name in cells if name not in aliases]
    assert sum(read(name)['seconds'] for name in times) <= duration['seconds'] <= 3240
    assert sorted(x.stem for x in folder.glob('*.npz')) == sorted([*times, 'partition', 'predictions'])
    return dict(n=len(train), k=k, assess=len(assess), decision=decision, cells=cells,
                fit_order=list(times), aliases=aliases, splits=splits)


def run(dataset, config):
    with patch.object(nested.base, 'experiment', experiment):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
