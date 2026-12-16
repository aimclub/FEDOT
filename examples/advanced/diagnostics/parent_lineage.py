"""H48. Trace new retained offspring to the immediately preceding population."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def lineage(pool, seen, parents, successor):
    reached, unknown = set(), set()
    todo = list(set(successor)-seen)
    traversed = set()
    while todo:
        uid = todo.pop()
        if uid in parents:
            reached.add(uid)
        elif uid in seen or uid not in pool:
            unknown.add(uid)
        elif uid not in traversed:
            traversed.add(uid)
            op = pool[uid].get('parent_operator') or {}
            previous = op.get('parent_individuals')
            if previous:
                todo.extend(previous)
            else:
                unknown.add(uid)
    return reached, unknown


def collect():
    replay = {(b['job'], b['generation']): b for b in json.loads((ROOT/'pairing.json').read_text())
              if not b['reverse']}
    for job in json.loads((ROOT/'ledger.json').read_text()):
        if 'history_sha' not in job:
            continue
        path, = (ROOT.parent/job['stage']/'jobs'/job['job']).glob('results/*/info/**/history.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == job['history_sha']
        x = json.loads(path.read_bytes())
        pool = {i['uid']: i for i in x['individuals_pool']}
        seen = set()
        for g, nxt in zip(x['_generations'], x['_generations'][1:]):
            if g['label'] == 'final_choices':
                break
            seen.update(g['data'])
            if nxt['label'] != '':
                continue
            b = replay[job['job'], g['generation_num']]
            parents = g['data']
            assert len(parents) == len(set(parents)) == b['size']
            tail = parents[-1]
            assert not b['odd'] or b['omitted'] == tail
            successor = set(nxt['data'])
            reached, unknown = lineage(pool, seen, set(parents), successor)
            yield dict(job=job['job'], gen=g['generation_num'], odd=b['odd'],
                       risk=b.get('lost_best', False), quality=b.get('lost_quality', False),
                       tail=tail, retained=tail in successor, descendant=tail in reached,
                       previous_in_pair=len(parents) >= 2 and parents[-2] in reached,
                       unresolved=sorted(unknown), parents_reached=sorted(reached),
                       fresh=len(successor-seen))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    rows = list(collect())
    assert len(rows) == sum(j.get('generations', 0) for j in json.loads((ROOT/'ledger.json').read_text()))
    if sys.argv[1:] == ['run']:
        with (ROOT/'result.json').open('x') as out:
            json.dump(rows, out)
    elif sys.argv[1:] == ['audit']:
        assert rows == json.loads((ROOT/'result.json').read_text())
    else:
        raise ValueError('run or audit')
    for key in ('odd', 'even', 'risk'):
        subset = [r for r in rows if (not r['odd'] if key == 'even' else r[key])]
        print(key, len(subset), dict(Counter({k: sum(bool(r[k]) for r in subset)
              for k in ('retained', 'descendant', 'previous_in_pair', 'unresolved', 'fresh')})))
