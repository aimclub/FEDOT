"""H57. Test a topology-only fitness shortcut without deleting mating candidates."""
import json
from pathlib import Path
import sys

import numpy as np

import frontend_fit
from frontend_fit import save
from structure_exchange import populations, tree

ROOT = Path(__file__).resolve().parent


def signature(t):
    name, branches = t
    if t == ('scaling', (('normalization', ()),)):
        return 'scaling', ()
    return name, tuple(sorted(signature(branch) for branch in branches))


def route(keys):
    first = {}
    return [first.setdefault(signature(tree(key)), i) for i, key in enumerate(keys)]


def mating():
    transfers = json.loads((ROOT/'h53-transfers.json').read_text())
    stats = {}
    for name, ids, prior in populations():
        keep = set(route(ids))
        children = transfers[name]
        assert len(children) == 10 and all(len(pair) == 2 for pair in children.values())
        raw = {g for pair in children.values() for g in pair}-set(prior)
        trimmed = {g for edge, pair in children.items() if set(map(int, edge)) <= keep
                   for g in pair}-set(prior)
        def effective(items):
            return {signature(tree(g)) for g in items}
        stats[name] = dict(removed=len(ids)-len(keep), available=len(raw), lost=len(raw-trimmed),
                           lost_signatures=len(effective(raw)-effective(trimmed)-effective(prior)))
    return stats


def compare(a, b):
    for key in ('ids', 'target', 'classes'):
        assert np.array_equal(a[key], b[key])
    x, y = a['p'], b['p']
    return dict(tv=float(.5*np.abs(x.astype(float)-y).sum(1).mean()),
                flips=int((x.argmax(1) != y.argmax(1)).sum()), exact=bool(np.array_equal(x, y)))


def decision(rows, same_winner):
    return (len(rows) >= 3 and same_winner and
            all(abs(r['relative']) <= .01 and all(f['tv'] < .01 and f['flips'] == 0
                                                  for f in r['folds']) for r in rows))


def audit():
    checked = frontend_fit.audit()
    saved = json.loads((ROOT/'h54-result.json').read_text())
    assert 0 < saved.pop('seconds') <= 240 and checked == saved
    history = json.loads((ROOT/'original.json').read_text())
    records = [(r['graph'], r['fitness'][0], 'reference', r['index']) for r in history['results'].values()]
    records.extend((r['key'], r['loss'], 'fresh', k) for k, r in enumerate(checked['fresh']))
    keys = [r[0] for r in records]
    assert len(set(keys)) == len(keys) == 29
    source = route(keys)
    rows = []
    for i, j in enumerate(source):
        if i == j:
            continue
        key, loss, folder, k = records[i]
        base, ref, prev, m = records[j]
        assert j < i and source[j] == j and tree(key)[0] == tree(base)[0]
        folds = []
        for f in range(3):
            with np.load(ROOT/folder/f'{k}-{f}.npz') as a, np.load(ROOT/prev/f'{m}-{f}.npz') as b:
                folds.append(compare(a, b))
        rows.append(dict(index=i, reuse=j, key=key, base=base, loss=loss, ref=ref,
                         relative=ref/loss-1, folds=folds))
    best = min(range(len(keys)), key=lambda i: records[i][1])
    routed = min(range(len(keys)), key=lambda i: records[source[i]][1])
    return dict(rows=rows, best=best, routed=routed, skipped=3*len(rows),
                passed=decision(rows, best == routed), mating=mating())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['run']:
        save(ROOT/'result.json', audit())
    elif sys.argv[1:] == ['audit']:
        result = audit()
        assert result == json.loads((ROOT/'result.json').read_text())
        print(json.dumps(result))
    else:
        raise ValueError('run or audit')
