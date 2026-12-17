"""Read-only H50 checks. Recompute logloss with two-sided dtype clipping."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


ROOT = Path(sys.argv[1]).resolve() if __name__ == '__main__' else Path(__file__).parent
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    assert sha(ROOT/'live_parent_search.py') == 'ac13a42502b9660a6be2bda825dd8022c5152490faaf8c95f09975b75fa880ee'
    assert sha(ROOT/'parent_diversity.py') == '8b39aa4bcf26902d76cca3c12085c429ceeecf7b3864566ec6f4b79b4e54160c'
    sys.path.insert(0, str(ROOT))

from live_parent_search import ARMS, MODELS, SEED, data, order, pairing
from parent_diversity import verify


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
                eps = np.finfo(p.dtype).eps
                selected = p[np.arange(len(valid)), y[valid]].astype(float)
                losses.append(-np.log(np.clip(selected, eps, 1 - eps)).mean())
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


def audit(ROOT):
    report = {}
    for arm in ARMS:
        report[arm] = audit_arm(ROOT/arm, arm, ROOT/'train.csv')
        elapsed = float((ROOT/arm/'seconds').read_text())
        assert 0 < elapsed <= 240
        report[arm]['seconds'] = elapsed
        hist = json.loads((ROOT/arm/'history.json').read_text())
        stats = list(hist['results'].values())
        report[arm]['running_best'] = [min(i['fitness'][0] for i in stats[:k]) for k in (5, 9, 13, 17)]
        report[arm]['history_sha'] = sha(ROOT/arm/'history.json')
        assert len(list((ROOT/arm).glob('*.npz'))) == 51
        assert len(list((ROOT/arm).glob('[0-9]*.json'))) == 17
    for k in range(5):
        for f in range(3):
            with np.load(ROOT/'original'/f'{k}-{f}.npz') as a, np.load(ROOT/'guard'/f'{k}-{f}.npz') as b:
                delta = float(np.max(np.abs(a['p'] - b['p'])))
                report['max_initial_delta'] = max(report.get('max_initial_delta', 0.), delta)
                assert delta <= (1e-5 if a['p'].dtype == np.float32 else 1e-12)
    report['mechanism'] = report['guard']['changes'] > 0 and not report['guard']['lost']
    report['gain_gate'] = report['mechanism'] and report['guard']['loss'] <= .99*report['original']['loss']
    return report



if __name__ == '__main__':
    result = audit(ROOT)
    elapsed = (ROOT/'FAILED').stat().st_mtime - (ROOT/'STARTED').stat().st_mtime
    assert 0 < elapsed <= 510
    result.update(seconds_to_failure=elapsed, manifest_sha=sha(ROOT/'manifest.json'))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
