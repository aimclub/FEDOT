"""H46. Fixed-size parent exposure at the GOLEM selection/crossover boundary."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


def protect(parents):
    """Move a worst-scoring UID to the unused tail only when strictly worse."""
    if len(parents) < 3 or len(parents) % 2 == 0:
        return parents
    values = [tuple(p.fitness.values) for p in parents]
    if values[-1] == max(values):
        return parents
    output = list(parents)
    index = values.index(max(values))
    output[index], output[-1] = output[-1], output[index]
    return output


def replay(rows, guarded):
    from golem.core.optimisers.fitness import SingleObjFitness
    from golem.core.optimisers.genetic.operators.crossover import Crossover, CrossoverTypesEnum
    from golem.core.optimisers.genetic.operators.reproduction import ReproductionController
    from golem.core.optimisers.genetic.operators.selection import Selection, SelectionTypesEnum

    parents = [SimpleNamespace(uid=u, fitness=SingleObjFitness(*score), graph=u)
               for u, score in rows.items()]
    params = SimpleNamespace(selection_types=(SelectionTypesEnum.tournament,),
                             crossover_types=(CrossoverTypesEnum.none,), crossover_prob=0.,
                             required_valid_ratio=.9, pop_size=len(parents))
    select = Selection(params)
    cross = Crossover(params, None, None)
    selected = []

    def choose(population, size):
        batch = select(population, size)
        selected.extend(p.uid for p in batch)
        return protect(batch) if guarded else batch

    random.seed(104803)
    controller = ReproductionController(params, choose, lambda x: x, cross)
    children = controller.reproduce_uncontrolled(parents, lambda x: x, len(parents))
    assert selected == list(rows)
    return [child.uid for child in children]


def check(rows, original, guarded):
    ids = list(rows)
    odd = len(rows) >= 3 and len(rows) % 2 == 1
    assert original == (ids[:-1] if odd else ids)
    assert len(set(guarded)) == len(guarded) == len(original)
    assert set(guarded) <= set(ids)
    if not odd:
        assert original == guarded
        return dict(odd=False)
    excluded, = set(ids)-set(guarded)
    assert rows[excluded] == max(rows.values())
    assert min(rows[u] for u in guarded) == min(rows.values())
    return dict(odd=True, omitted=ids[-1], alternative=excluded,
                improved=rows[excluded] > rows[ids[-1]],
                lost_best=min(rows[u] for u in original) > min(rows.values()),
                lost_quality=min(rows[u][0] for u in original) > min(v[0] for v in rows.values()))


def collect(audit=False):
    prior = iter(json.loads((ROOT/'result.json').read_text())) if audit else None
    for job in json.loads((ROOT/'ledger.json').read_text()):
        if 'history_sha' not in job:
            continue
        path, = (ROOT.parent/job['stage']/'jobs'/job['job']).glob('results/*/info/**/history.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == job['history_sha']
        x = json.loads(path.read_bytes())
        scores = {i['uid']: i['fitness']['_values'] for i in x['individuals_pool']}
        count = 0
        for g in x['_generations']:
            if g['label'] == 'final_choices':
                break
            if g['label'] not in ('extended_initial_assumptions', ''):
                continue
            count += int(g['label'] == '')
            values = {u: scores[u] for u in g['data']}
            assert values and all(len(v) == 2 and all(map(math.isfinite, v)) for v in values.values())
            for reverse in [False, True]:
                rows = dict(reversed(list(values.items()))) if reverse else values
                if audit:
                    saved = next(prior)
                    base, trial = saved['base'], saved['trial']
                    expected = list(rows)
                    if len(rows) > 1 and len(rows) % 2:
                        pos = list(rows.values()).index(max(rows.values()))
                        if rows[expected[-1]] < max(rows.values()):
                            expected[pos] = expected[-1]
                        expected.pop()
                    assert trial == expected
                else:
                    base, trial = replay(rows, False), replay(rows, True)
                record = dict(job=job['job'], generation=g['generation_num'], extended=bool(g['label']),
                              complete=job['complete'], reverse=reverse, size=len(rows),
                              duplicates=len(g['data'])-len(rows), base=base, trial=trial,
                              **check(rows, base, trial))
                if audit:
                    assert record == saved
                yield record
        assert count == job['generations']
    if audit:
        assert next(prior, None) is None


def summary(records):
    result = {}
    for reverse in [False, True]:
        subset = [r for r in records if r['reverse'] == reverse]
        result['reverse' if reverse else 'recorded'] = dict(
            histories=len({r['job'] for r in subset}), batches=len(subset),
            affected_jobs=len({r['job'] for r in subset if r.get('lost_best')}),
            **{k: sum(r.get(k, 0) for r in subset)
               for k in ('odd', 'duplicates', 'improved', 'lost_best', 'lost_quality')})
    return result


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['run'], ['audit']):
        raise RuntimeError('use run or audit with assertions enabled')
    start = time.monotonic()
    verify = sys.argv[1] == 'audit'
    records = list(collect(verify))
    if not verify:
        with (ROOT/'result.json').open('x') as out:
            json.dump(records, out)
    print(json.dumps(summary(records)), time.monotonic()-start)
