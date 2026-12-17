"""H50. Equal-fit TRAIN experiment at the GOLEM reproduction boundary."""
import csv
from datetime import timedelta
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from parent_diversity import family_guard, verify

ROOT = Path(__file__).resolve().parent
MODELS = ('logit', 'knn', 'dt', 'lda', 'rf')
TRANSFORMS = ('scaling', 'normalization', 'pca')
SEED = 104810
ARMS = ('original', 'guard')


def data(path):
    with path.open() as src:
        rows = list(csv.reader(src, quotechar="'"))
    ids = np.array([int(r[0]) for r in rows])
    features = np.array([r[1:-1] for r in rows], dtype=float)
    classes, y = np.unique([r[-1].strip("'") for r in rows], return_inverse=True)
    assert len(set(ids)) == len(y) and np.isfinite(features).all()
    return ids, features, y, classes


def order(items, seed, generation):
    items = list(items)
    random.Random(seed + 100*generation).shuffle(items)
    return items


def pairing(rows, families, arm):
    ids = list(rows)
    assert len(ids) == 5 and arm in ARMS
    keep = family_guard(rows, families) if arm == 'guard' else ids[:-1]
    omitted, = set(ids)-set(keep)
    return keep + [omitted]


def save(path, value):
    with path.open('x') as out:
        json.dump(value, out, allow_nan=False, indent=1)


def worker(folder, arm, source, seed=SEED, steps=3):
    from fedot.core.data.data import InputData
    from fedot.core.optimisers.objective.data_objective_eval import PipelineObjectiveEvaluate
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
    from fedot.core.pipelines.pipeline_graph_generation_params import get_pipeline_generation_params
    from fedot.core.pipelines.verification import rules_by_task
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    from fedot.core.utils import set_random_seed
    from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
    from golem.core.optimisers.genetic.operators.base_mutations import MutationTypesEnum
    from golem.core.optimisers.genetic.operators.crossover import Crossover
    from golem.core.optimisers.genetic.operators.mutation import Mutation
    from golem.core.optimisers.genetic.operators.reproduction import ReproductionController
    from golem.core.optimisers.genetic.operators.selection import Selection
    from golem.core.optimisers.objective.objective import Objective
    from golem.core.optimisers.opt_history_objects.individual import Individual

    ids, x, y, labels = data(source)
    split = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
    task = Task(TaskTypesEnum.classification)
    set_random_seed(104735)
    req = PipelineComposerRequirements(primary=TRANSFORMS, secondary=MODELS + TRANSFORMS,
                                       max_depth=4, n_jobs=8, parallelization_mode='sequential')
    gp = get_pipeline_generation_params(req, rules_by_task(task.task_type), task)
    params = GPAlgorithmParameters(pop_size=5, mutation_prob=1., variable_mutation_num=False,
                                   mutation_types=(MutationTypesEnum.single_change, MutationTypesEnum.single_add))
    select = Selection(params)
    cross = Crossover(params, req, gp)
    mutate = Mutation(params, req, gp)
    results, rounds, used = {}, [], set()
    fits = []
    real_fit = Pipeline.fit

    def counted(pipe, *args, **kwargs):
        fits.append(dict(jobs=kwargs['n_jobs'], fold=kwargs['fold_id']))
        return real_fit(pipe, *args, **kwargs)

    def inputs(idx):
        return InputData(idx=ids[idx], features=x[idx], target=y[idx], task=task, data_type=DataTypesEnum.table)

    def folds():
        for train, valid in split:
            yield inputs(train), inputs(valid)

    def evaluate(ind, gen):
        graph = gp.adapter.restore(ind.graph)
        key = graph.root_node.descriptive_id
        assert key not in used
        used.add(key)
        index = len(results)
        def metric(pipe, reference_data, fold_id, **kwargs):
            p = pipe.predict(reference_data, output_mode='full_probs').predict
            np.savez(folder/f'{index}-{fold_id}.npz', ids=reference_data.idx,
                     target=reference_data.target, p=p, classes=labels)
            return log_loss(reference_data.target, p)

        obj = Objective(metric, {'complexity': lambda pipe, **kw: len(pipe.nodes)/10})
        evaluator = PipelineObjectiveEvaluate(obj, folds, eval_n_jobs=8, time_constraint=timedelta(seconds=15))
        with patch.object(Pipeline, 'fit', counted):
            fit = evaluator.evaluate(graph)
        if not fit.valid:
            save(folder/'invalid.json', dict(key=key, index=index, fits=fits))
            raise RuntimeError(f'invalid CV {index}')
        ind.set_evaluation_result(fit)
        ind.set_native_generation(gen)
        record = dict(index=index, graph=key, root=graph.root_node.operation.operation_type, nodes=len(graph.nodes),
                      fitness=list(map(float, fit.values)), parents=[p.uid for p in ind.parents_from_prev_generation])
        results[ind.uid] = record
        save(folder/f'{index}.json', record)
        return ind

    population = []
    for model in MODELS:
        pipeline = PipelineBuilder().add_node('scaling').add_node(model).build()
        population.append(evaluate(Individual(gp.adapter.adapt(pipeline)), 0))

    for gen in range(1, steps+1):
        parents = order(population, seed, gen)
        by_id = {i.uid: i for i in parents}
        scores = {u: results[u]['fitness'] for u in by_id}
        family = {u: results[u]['root'] for u in by_id}
        chosen = pairing(scores, family, arm)
        elite = min(scores, key=scores.get)
        offspring, attempts = [], []
        for attempt in range(6):
            if len(offspring) == 4:
                break
            random.seed(seed + 100*gen + attempt)
            np.random.seed(seed + 100*gen + attempt)
            trace = dict(request=5, proposals=[])
            attempts.append(trace)

            def choose(pop, size):
                selected = select(pop, size)
                trace['selected'] = [p.uid for p in selected]
                assert size == 5 and trace['selected'] == list(by_id)
                return [by_id[u] for u in chosen]

            def breed(batch):
                trace['pairs'] = [[a.uid, b.uid] for a, b in cross.crossover_parents_selection(batch)]
                crossed = cross(batch)
                trace['cross'] = [[i.uid, [p.uid for p in i.parents]] for i in crossed]
                return crossed

            def accept(batch):
                accepted = []
                for child in batch:
                    pipe = gp.adapter.restore(child.graph)
                    key = pipe.root_node.descriptive_id
                    ops = [n.operation.operation_type for n in pipe.nodes]
                    reason = 'accepted'
                    if len(accepted)+len(offspring) >= 4:
                        reason = 'quota'
                    elif key in used:
                        reason = 'duplicate'
                    elif len(ops) > 4 or sum(op in MODELS for op in ops) != 1:
                        reason = 'shape'
                    trace['proposals'].append(dict(uid=child.uid, graph=key, status=reason,
                                                   parents=[p.uid for p in child.parents]))
                    if reason == 'accepted':
                        accepted.append(evaluate(child, gen))
                return accepted

            controller = ReproductionController(params, choose, mutate, breed)
            offspring.extend(controller.reproduce_uncontrolled(parents, accept, 5))
            save(folder/f'gen-{gen}-{attempt}.json', trace)
        assert len(offspring) == 4, 'fresh proposal budget exhausted'
        population = [by_id[elite]] + offspring
        rounds.append(dict(requested=list(by_id), paired=chosen, elite=elite,
                           retained=[i.uid for i in population], attempts=attempts))
    best = min(results, key=lambda uid: results[uid]['fitness'])
    save(folder/'history.json', dict(results=results, rounds=rounds, fits=fits, best=best))

def audit_arm(folder, arm, source, seed=SEED, steps=3):
    ids, x, y, labels = data(source)
    split = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
    history = json.loads((folder/'history.json').read_text())
    records = history['results']
    assert len(history['rounds']) == steps
    assert len(records) == len({r['graph'] for r in records.values()}) == 5+steps*4
    assert history['fits'] == [dict(jobs=8, fold=f) for _ in records for f in range(3)]
    for k, r in enumerate(records.values()):
        assert k == r['index'] and r == json.loads((folder/f'{k}.json').read_text())
        losses = []
        for f, (_, valid) in enumerate(split):
            with np.load(folder/f'{k}-{f}.npz') as arrays:
                p = arrays['p']
                assert np.array_equal(arrays['ids'].ravel(), ids[valid])
                assert np.array_equal(arrays['target'].ravel(), y[valid])
                assert np.array_equal(arrays['classes'], labels)
                assert p.shape == (len(valid), len(labels)) and np.isfinite(p).all()
                assert np.all((0 <= p) & (p <= 1)) and np.allclose(p.sum(1), 1)
                # LDA can emit float32. Match sklearn's dtype-specific clipping
                # and the double precision of its indicator-weighted logarithm.
                selected = p[np.arange(len(valid)), y[valid]]
                losses.append(-np.log(np.clip(selected.astype(float), np.finfo(p.dtype).eps, 1)).mean())
        assert np.allclose(r['fitness'], [np.mean(losses), r['nodes']/10], atol=1e-10, rtol=0)
    current = list(records)[:5]
    assert [records[u]['root'] for u in current] == list(MODELS)
    initial = min(records[u]['fitness'][0] for u in current)
    changes, rejected, cross_children, lost = 0, 0, 0, 0
    for gen, step in enumerate(history['rounds'], 1):
        ids_in = order(current, seed, gen)
        assert ids_in == step['requested']
        scores = {u: records[u]['fitness'] for u in ids_in}
        families = {u: records[u]['root'] for u in ids_in}
        paired = step['paired']
        assert sorted(paired) == sorted(ids_in)
        if arm == 'guard':
            verify(scores, families, paired[:-1])
            assert paired == pairing(scores, families, arm)
        else:
            assert paired == ids_in
        changes += int(paired != ids_in)
        lost += int(min(scores[u] for u in paired[:-1]) > min(scores.values()))
        elite = min(scores, key=scores.get)
        assert elite == step['elite']
        children = []
        assert 1 <= len(step['attempts']) <= 6
        for num, batch in enumerate(step['attempts']):
            assert batch == json.loads((folder/f'gen-{gen}-{num}.json').read_text())
            assert batch['selected'] == ids_in and batch['request'] == 5
            assert batch['pairs'] == [paired[:2], paired[2:4]]
            assert len(batch['cross']) == 4
            crossed = {}
            for i, (uid, parents) in enumerate(batch['cross']):
                if uid in ids_in:
                    assert uid == paired[i]
                    crossed[uid] = [uid]
                else:
                    assert set(parents) == set(batch['pairs'][i//2])
                    crossed[uid] = parents
                    cross_children += 1
            rejected += 4 - len(batch['proposals'])
            for item in batch['proposals']:
                if item['status'] != 'accepted':
                    rejected += 1
                    continue
                uid = item['uid']
                parent, = item['parents']
                assert records[uid]['graph'] == item['graph']
                assert set(records[uid]['parents']) == set(crossed[parent])
                children.append(uid)
        assert children == list(records)[5+4*(gen-1):5+4*gen]
        current = [elite] + children
        assert step['retained'] == current
    winner = history['best']
    assert records[winner]['fitness'] == min(r['fitness'] for r in records.values())
    assert records[winner]['fitness'] == min(records[u]['fitness'] for u in current)
    return dict(initial=initial, winner=records[winner]['graph'], loss=records[winner]['fitness'][0],
                fits=len(history['fits']), changes=changes, lost=lost, rejected=rejected, crossed=cross_children)


def audit():
    report = {}
    for arm in ARMS:
        report[arm] = audit_arm(ROOT/arm, arm, ROOT/'train.csv')
        elapsed = float((ROOT/arm/'seconds').read_text())
        assert 0 < elapsed <= 240
        report[arm]['seconds'] = elapsed
    deltas = []
    for k in range(5):
        for f in range(3):
            with np.load(ROOT/'original'/f'{k}-{f}.npz') as a, np.load(ROOT/'guard'/f'{k}-{f}.npz') as b:
                delta = float(np.max(np.abs(a['p'] - b['p'])))
                deltas.append(delta)
                assert delta <= (1e-5 if a['p'].dtype == np.float32 else 1e-12)
    report['max_initial_delta'] = max(deltas)
    report['mechanism'] = report['guard']['changes'] > 0 and not report['guard']['lost']
    report['gain_gate'] = report['mechanism'] and report['guard']['loss'] <= .99*report['original']['loss']
    return report


def suite():
    start = time.monotonic()
    for arm in ARMS:
        path = ROOT/arm
        path.mkdir()
        t = time.monotonic()
        with (path/'worker.log').open('x') as out:
            subprocess.run([sys.executable, '-B', __file__, 'worker', arm], timeout=240, cwd=path,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic()-t
        (path/'seconds').write_text(str(elapsed))
        assert elapsed <= 240
    report = audit()
    report['stage_seconds'] = time.monotonic()-start
    assert report['stage_seconds'] <= 510
    save(ROOT/'audit.json', report)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['suite']:
        suite()
    elif sys.argv[1:] == ['audit']:
        print(json.dumps(audit()))
    elif sys.argv[1] == 'worker' and sys.argv[2] in ARMS:
        worker(ROOT/sys.argv[2], sys.argv[2], ROOT/'train.csv')
    else:
        raise ValueError('unknown action')
