"""H54. Fixed-cost screen of H53 direct offspring on the audited TRAIN split."""
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from live_parent_search import data, save
from structure_exchange import graph_id, rebuild, runtime, tree

ROOT = Path(__file__).resolve().parent


def select(rows, seen, quota):
    # Round-robin across heads within each priority tier to avoid ordering by model name.
    from collections import Counter
    counts, output = Counter(), []
    for tier in ('recorded', 'optimal', 'exclusive'):
        options = {}
        for gen in range(1, 4):
            for arm in ('original', 'guard'):
                name = f'{arm}-{gen}'
                for key in rows[name][tier]:
                    if key not in seen and key in rows[name]['exclusive']:
                        options.setdefault(key, name)
        while options:
            key = min(options, key=lambda g: (counts[tree(g)[0]], list(options).index(g)))
            counts[tree(key)[0]] += 1
            output.append(dict(key=key, source=options.pop(key), tier=tier))
            seen.add(key)
            if len(output) == quota:
                return output
    raise ValueError('not enough distinct unseen graphs')


def plan():
    rows = json.loads((ROOT/'h53-result.json').read_text())
    seen = {r['graph'] for arm in ('original', 'guard')
            for r in json.loads((ROOT/f'{arm}.json').read_text())['results'].values()}
    return select(rows, seen, 12)


def evaluate(folder, source, items):
    from fedot.core.data.data import InputData
    from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    from fedot.core.utils import set_random_seed
    from golem.core.optimisers.objective.objective import Objective

    ids, x, y, labels = data(source)
    split = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
    task = Task(TaskTypesEnum.classification)
    set_random_seed(104735)
    gp = runtime()

    def inputs(idx):
        return InputData(idx=ids[idx], features=x[idx], target=y[idx], task=task, data_type=DataTypesEnum.table)

    def folds():
        for train, valid in split:
            yield inputs(train), inputs(valid)

    original = Pipeline.fit
    fits = []

    def counted(pipe, *args, **kwargs):
        fits.append([k, kwargs['fold_id'], kwargs['n_jobs']])
        return original(pipe, *args, **kwargs)

    for k, item in enumerate(items):
        key = item['key']
        g = rebuild(tree(key))
        assert graph_id(gp, g) == key and gp.verifier(g)
        pipeline = gp.adapter.restore(g)

        def metric(pipe, reference_data, fold_id, **kwargs):
            p = pipe.predict(reference_data, output_mode='full_probs').predict
            np.savez(folder/f'{k}-{fold_id}.npz', ids=reference_data.idx,
                     target=reference_data.target, p=p, classes=labels)
            return log_loss(reference_data.target, p)

        obj = Objective(metric, {'complexity': lambda pipe, **kw: len(pipe.nodes)/10})
        evaluator = PipelineObjectiveEvaluate(obj, folds, eval_n_jobs=8, time_constraint=timedelta(seconds=15))
        with patch.object(Pipeline, 'fit', counted):
            fit = evaluator.evaluate(pipeline)
        if not fit.valid:
            save(folder/'invalid.json', dict(item=item, fits=fits))
            raise RuntimeError(f'invalid CV {k}')
        save(folder/f'{k}.json', dict(item=item, fitness=list(map(float, fit.values)), fits=fits[-3:]))
    assert len(fits) == 3*len(items)


def score(p, target):
    assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)) and np.allclose(p.sum(1), 1)
    eps = np.finfo(p.dtype).eps
    v = p[np.arange(len(target)), target].astype(float)
    return float(-np.log(np.clip(v, eps, 1-eps)).mean())


def recheck(folder, source, k, key, fitness):
    from structure_exchange import subtrees
    ids, x, y, labels = data(source)
    losses = []
    for f, (_, valid) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y)):
        with np.load(folder/f'{k}-{f}.npz') as arrays:
            assert np.array_equal(arrays['ids'].ravel(), ids[valid])
            assert np.array_equal(arrays['target'].ravel(), y[valid])
            assert np.array_equal(arrays['classes'], labels)
            assert arrays['p'].shape == (len(valid), len(labels))
            losses.append(score(arrays['p'], y[valid]))
    assert np.allclose(fitness, [np.mean(losses), len(list(subtrees(tree(key))))/10], rtol=0, atol=1e-10)
    return losses


def audit():
    source = ROOT/'train.csv'
    folder = ROOT/'fresh'
    ref = json.loads((ROOT/'original.json').read_text())
    records = list(ref['results'].values())
    assert len(records) == 17 and len(ref['fits']) == 51
    assert len(list(folder.glob('*.npz'))) == 36
    for i, record in enumerate(records):
        assert record['index'] == i
        recheck(ROOT/'reference', source, i, record['graph'], record['fitness'])
    initial = {r['root']: r['fitness'][0] for r in records[:5]}
    transfers = json.loads((ROOT/'h53-transfers.json').read_text())
    result = []
    for i, item in enumerate(plan()):
        key = item['key']
        record = json.loads((folder/f'{i}.json').read_text())
        assert record['item'] == item and record['fits'] == [[i, f, 8] for f in range(3)]
        assert any(key in pair for pair in transfers[item['source']].values())
        losses = recheck(folder, source, i, key, record['fitness'])
        root = tree(key)[0]
        loss = record['fitness'][0]
        result.append(dict(**item, folds=losses, root=root, loss=loss, scaled=initial[root],
                           gain=loss <= .99*initial[root]))
    baseline = min(r['fitness'][0] for r in records)
    best = min(list(initial.values()) + [r['loss'] for r in result])
    return dict(control=baseline, transfer=best, passed=best <= .99*baseline,
                improved=sum(i['gain'] for i in result), fresh=result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['plan']:
        print(json.dumps(plan()))
    elif sys.argv[1:] == ['run']:
        t = time.monotonic()
        folder = ROOT/'fresh'
        folder.mkdir()
        evaluate(folder, ROOT/'train.csv', plan())
        report = audit()
        report['seconds'] = time.monotonic()-t
        assert report['seconds'] <= 240
        save(ROOT/'result.json', report)
    elif sys.argv[1:] == ['audit']:
        report = json.loads((ROOT/'result.json').read_text())
        assert 0 < report.pop('seconds') <= 240 and audit() == report
        print(json.dumps(report))
    else:
        raise ValueError('plan, run or audit')
