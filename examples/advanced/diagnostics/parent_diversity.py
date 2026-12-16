"""H47. Preserve distinct root operations under fixed odd-batch pairing."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parent


def family_guard(rows, family):
    ids = list(rows)
    if len(ids) == 1 or len(ids) % 2 == 0:
        return ids
    counts = Counter(family.values())
    best = min(rows.values())
    tied = sum(value == best for value in rows.values()) > 1
    # Protect the unique best tuple. Then prefer dropping a redundant root.
    candidates = [u for u in ids if tied or rows[u] != best]
    drop = max(candidates, key=lambda u: (counts[family[u]] > 1, rows[u], u == ids[-1]))
    ids[ids.index(drop)] = ids[-1]
    return ids[:-1]


def verify(rows, family, chosen):
    ids = list(rows)
    if len(ids) == 1 or len(ids) % 2 == 0:
        assert chosen == ids
        return
    assert len(set(chosen)) == len(chosen) == len(rows)-1 and set(chosen) < set(rows)
    best = min(rows.values())
    assert min(rows[u] for u in chosen) == best
    # Exhaustive leave-one-out oracle, independent of the counting heuristic.
    def key(omit):
        retained = [u for u in rows if u != omit]
        return (min(rows[u] for u in retained) == best, len({family[u] for u in retained}), rows[omit])
    omitted, = set(ids)-set(chosen)
    assert key(omitted) == max(map(key, ids))


def run(audit):
    batches = json.loads((ROOT/'pairing.json').read_text())
    jobs = {j['job']: j for j in json.loads((ROOT/'ledger.json').read_text())}
    saved = json.loads((ROOT/'result.json').read_text()) if audit else []
    report, totals = [], Counter()
    current = None
    for b in batches:
        if b['reverse']:
            continue
        j = jobs[b['job']]
        if current != j['job']:
            current = j['job']
            path, = (ROOT.parent/j['stage']/'jobs'/current).glob('results/*/info/**/history.json')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == j['history_sha']
            history = json.loads(path.read_bytes())
            pool = {i['uid']: i for i in history['individuals_pool']}
        g, = [g for g in history['_generations'] if g['generation_num'] == b['generation']
              and g['label'] in ('extended_initial_assumptions', '')]
        rows = {u: pool[u]['fitness']['_values'] for u in g['data']}
        family = {}
        for u in rows:
            nodes = pool[u]['graph']['operator']['_nodes']
            internal = {p for n in nodes for p in n['_nodes_from']}
            root, = [n for n in nodes if n['uid'] not in internal]
            family[u] = root['content']['name'].split('/')[0]
        chosen = saved[len(report)]['ids'] if audit else family_guard(rows, family)
        verify(rows, family, chosen)
        assert len(chosen) == len(b['base']) == len(b['trial'])
        def richness(group):
            return len({family[u] for u in group})
        counts = [richness(group) for group in (b['base'], b['trial'], chosen)]
        assert counts[2] >= max(counts[:2])
        record = dict(job=current, generation=b['generation'], ids=chosen, roots=counts)
        report.append(record)
        totals.update(batches=1, odd=int(b['odd']), score_only_loses=int(counts[1] < counts[0]),
                      gain_over_base=int(counts[2] > counts[0]), gain_over_score=int(counts[2] > counts[1]),
                      different_drop=int(set(chosen) != set(b['trial'])))
    if audit:
        assert saved == report
    else:
        with (ROOT/'result.json').open('x') as out:
            json.dump(report, out)
    print(json.dumps(totals, sort_keys=True))


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['run'], ['audit']):
        raise ValueError('run or audit with checks')
    run(sys.argv[1] == 'audit')
