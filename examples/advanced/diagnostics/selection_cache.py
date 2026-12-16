"""H45. Is a two-node graph's cached model safe in an embedded context?"""
import json
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

CASES = ('cold', 'shared-LN', 'shared-NL', 'split-LN', 'split-NL')
ROOT = Path(__file__).resolve().parent


def data(seed=104801, size=180):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(size, 5))
    y = np.arange(size) % 3
    x[:, 0] = np.exp(1.7*x[:, 0]+.9*y)
    x[:, 1] += .5*y
    return x, y


def caches(folder, split):
    from fedot.core.caching.operations_cache import OperationsCache
    from fedot.core.caching.predictions_cache import PredictionsCache
    from fedot.core.caching.preprocessing_cache import PreprocessingCache

    # SingletonMeta caches by class. A different path alone is insufficient.
    class LinearOperations(OperationsCache):
        pass

    class LinearPredictions(PredictionsCache):
        pass

    def bank(name, ops, preds):
        path = folder/name
        path.mkdir()
        result = dict(operations_cache=ops(str(path), use_stats=True),
                      predictions_cache=preds(str(path), use_stats=True))
        for cache in result.values():
            if cache._db.db_path.parent != path:
                raise RuntimeError('cache directory reused')
        return result

    base = bank('common', OperationsCache, PredictionsCache)
    base['preprocessing_cache'] = PreprocessingCache(str(folder/'common'))
    linear = dict(base, **bank('linear', LinearOperations, LinearPredictions)) if split else base
    return base, linear


def worker(folder, case, seed=104801, size=180, smoke=False):
    from examples.advanced.diagnostics import quantile_logit_integration as hook
    from fedot.core.data.data import InputData
    from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    from fedot.core.utils import set_random_seed
    from golem.core.optimisers.objective.objective import Objective

    set_random_seed(104735)
    hook.install(folder)
    x, y = data(seed, size)
    base, linear = ({}, {}) if case == 'cold' else caches(folder, case.startswith('split'))
    order = 'LN' if case == 'cold' else case[-2:]*2
    if smoke:
        order = 'LL'

    def inputs(ids):
        return InputData(idx=ids, features=x[ids], target=y[ids], task=Task(TaskTypesEnum.classification),
                         data_type=DataTypesEnum.table)

    def folds():
        for train, valid in StratifiedKFold(3, shuffle=True, random_state=42).split(x, y):
            yield inputs(train), inputs(valid)

    records = []
    for step, code in enumerate(order):
        builder = PipelineBuilder().add_node('scaling').add_node('logit')
        if code == 'N':
            builder.add_node('knn')
        graph = builder.build()
        graph.replace_n_jobs_in_nodes(8)
        bank = linear if hook.graph_eligible(graph) else base
        observed = []

        def metric(pipeline, reference_data, predictions_cache, fold_id, **kwargs):
            node = next(n for n in pipeline.nodes if n.operation.operation_type == 'logit')
            model = node.fitted_operation
            pred = pipeline.predict(reference_data, output_mode='full_probs',
                                    predictions_cache=predictions_cache, fold_id=fold_id).predict
            np.savez(folder/f'{step}-{fold_id}.npz', idx=reference_data.idx,
                     target=reference_data.target, pred=pred)
            observed.append(dict(model=type(model).__name__, key=node.descriptive_id,
                                 active=bool(getattr(model, '_representation', None))))
            return log_loss(reference_data.target, pred)

        evaluator = PipelineObjectiveEvaluate(Objective(metric), folds, eval_n_jobs=8,
                                              time_constraint=timedelta(seconds=10), **bank)
        fitness = evaluator.evaluate(graph)
        if not fitness.valid or len(observed) != 3:
            raise RuntimeError('invalid evaluation')
        records.append(dict(graph=code, loss=float(fitness.value), folds=observed,
                            hits=bank['operations_cache']._db.get_effectiveness() if bank else None))
    with (folder/'result.json').open('x') as out:
        json.dump(records, out, allow_nan=False, default=float)


def read(folder, order, seed=104801, size=180):
    records = json.loads((folder/'result.json').read_text())
    assert ''.join(r['graph'] for r in records) == order
    x, y = data(seed, size)
    for step, record in enumerate(records):
        losses, probs = [], []
        assert len(record['folds']) == 3
        for fold, (_, ids) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y)):
            with np.load(folder/f'{step}-{fold}.npz') as arrays:
                p = arrays['pred']
                assert np.array_equal(arrays['idx'].ravel(), ids)
                assert np.array_equal(arrays['target'].ravel(), y[ids])
                assert p.shape == (len(ids), 3) and np.isfinite(p).all()
                assert np.all((0 <= p) & (p <= 1)) and np.allclose(p.sum(1), 1)
                losses.append(-np.log(np.clip(p[np.arange(len(ids)), y[ids]], np.finfo(p.dtype).eps, 1)).mean())
                probs.append(p)
        assert abs(np.mean(losses) - record['loss']) < 1e-10
        record['probs'] = np.vstack(probs)
    return records


def correct(record):
    expected = record['graph'] == 'L'
    return all(f['active'] == expected and f['model'] == (
        'QuantileLogisticRegression' if expected else 'LogisticRegression') for f in record['folds'])


def audit():
    assert __debug__
    ref, results = {}, {}
    for case in CASES:
        folder = ROOT/case
        elapsed = float((folder/'seconds').read_text())
        assert 0 < elapsed <= 90
        records = read(folder, 'LN' if case == 'cold' else case[-2:]*2)
        if case == 'cold':
            assert all(map(correct, records))
            ref = {r['graph']: r for r in records}
        events = [json.loads(l) for l in (folder/'operations.jsonl').read_text().splitlines()]
        fitted = [e for e in events if e['status'] == 'complete']
        assert all(e['active'] and e['budget'] <= 7.19112 for e in fitted)
        assert not any(e['status'] == 'failed' for e in events)
        details = []
        for i, record in enumerate(records):
            original = ref[record['graph']]
            assert all(f['key'] == ref['L']['folds'][0]['key'] for f in record['folds'])
            delta = float(np.max(np.abs(original['probs']-record['probs'])))
            if case.startswith('split') or i == 0:
                assert correct(record) and delta <= 1e-12
            if i >= 2:
                assert record['hits'][2] > records[i-2]['hits'][2]
            details.append(dict(graph=record['graph'], loss=record['loss'], correct=correct(record),
                                models=[f['model'] for f in record['folds']], max_delta=delta,
                                hits=record['hits']))
        if not case.startswith('shared'):
            assert len(fitted) == 3
        results[case] = dict(seconds=elapsed, evaluations=details, active_fits=len(fitted))
    results['collision'] = {k: not results[k]['evaluations'][1]['correct']
                            and results[k]['evaluations'][1]['max_delta'] > 1e-8
                            for k in CASES if k.startswith('shared')}
    return results


def suite():
    start = time.monotonic()
    for case in CASES:
        path = ROOT/case
        path.mkdir()
        before = time.monotonic()
        with (path/'worker.log').open('x') as out:
            subprocess.run([sys.executable, '-B', __file__, 'worker', case], cwd=path, check=True,
                           timeout=90, stdout=out, stderr=subprocess.STDOUT)
        elapsed = time.monotonic()-before
        (path/'seconds').write_text(str(elapsed))
        if elapsed > 90:
            raise TimeoutError(case)
    report = audit()
    report['stage_seconds'] = time.monotonic()-start
    assert report['stage_seconds'] <= 480
    with (ROOT/'audit.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['suite']:
        suite()
    elif sys.argv[1:] == ['audit']:
        print(json.dumps(audit()))
    elif sys.argv[1] == 'worker' and sys.argv[2] in CASES:
        worker(ROOT/sys.argv[2], sys.argv[2])
    else:
        raise ValueError('unknown action')
