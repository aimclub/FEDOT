"""H51: test whether a displaced same-model parent was predictively redundant."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def distance(a, b):
    assert a.shape == b.shape and a.ndim == 2
    for p in (a, b):
        assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1)
    return dict(tv=float(.5*np.abs(a.astype(float)-b).sum(1).mean()),
                changed=int((a.argmax(1) != b.argmax(1)).sum()), n=len(a))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(stage, report):
    history = {}
    for arm in ('original', 'guard'):
        path = stage/arm/'history.json'
        assert sha(path) == report[arm]['history_sha']
        history[arm] = json.loads(path.read_text())
    original, guard = history['original'], history['guard']
    gr = guard['results']
    orig = original['results']
    for gen, step in enumerate(guard['rounds'], 1):
        elite = step['elite']
        omitted = step['paired'][-1]
        if step['requested'][-1] != elite or omitted == elite or gr[elite]['root'] != gr[omitted]['root']:
            continue
        counterpart = {orig[u]['graph']: u for u in original['rounds'][gen-1]['requested']}
        members = [elite, omitted]
        control = [counterpart[gr[u]['graph']] for u in members]
        assert control[1] in original['rounds'][gen-1]['paired'][:-1]
        assert control[0] == original['rounds'][gen-1]['elite']
        folds = []
        for f in range(3):
            probs, ids = [], None
            for u, v in zip(members, control):
                with np.load(stage/'guard'/f"{gr[u]['index']}-{f}.npz") as a, np.load(
                        stage/'original'/f"{orig[v]['index']}-{f}.npz") as b:
                    for key in ('ids', 'target', 'classes', 'p'):
                        assert np.array_equal(a[key], b[key])
                    if ids is None:
                        ids = a['ids']
                    assert np.array_equal(ids, a['ids'])
                    probs.append(a['p'])
            folds.append(distance(*probs))
        mean = float(np.mean([m['tv'] for m in folds]))
        yield dict(gen=gen, root=gr[elite]['root'], elite=gr[elite]['graph'],
                   omitted=gr[omitted]['graph'], folds=folds, mean_tv=mean,
                   different=mean >= .01 and min(m['tv'] for m in folds) >= .005,
                   parent_of_control_winner=control[1] in orig[original['best']]['parents'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    here = Path(__file__).resolve().parent
    stage = here.parent/'live-parent-selection-20261217'
    evidence = here/'independent-audit.json'
    report = json.loads(evidence.read_text())
    assert sha(stage/'manifest.json') == report['manifest_sha']
    result = list(pairs(stage, report))
    if sys.argv[1:] == ['run']:
        with (here/'result.json').open('x') as out:
            json.dump(result, out, indent=2)
    elif sys.argv[1:] == ['audit']:
        assert json.loads((here/'result.json').read_text()) == result
    else:
        raise ValueError('run or audit')
    print(json.dumps(result))
