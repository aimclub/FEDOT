"""H71. Cross-fitted temperature with a fixed score test at the identity."""
import json
from pathlib import Path
import sys

import numpy as np


def nll(p, y, temp):
    z = np.maximum(p, 1e-300)**(1/temp)
    z /= z.sum(axis=1, keepdims=True)
    assert np.array_equal(z.argmax(1), p.argmax(1))
    return -np.log(np.clip(z[np.arange(len(y)), y], 1e-15, 1))


def choose(p, y, temperature):
    """Use only the calibration fit half to test the inverse-temperature gradient."""
    assert p.shape[1] > 2 and len(y) == len(p) >= 2 and .5 <= temperature <= 2
    assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1)
    assert np.isin(y, np.arange(p.shape[1])).all()
    z = np.log(np.maximum(p, 1e-300))
    g = (p*z).sum(1)-z[np.arange(len(y)), y]
    mu, se = float(g.mean()), float(g.std(ddof=1)/np.sqrt(len(g)))
    accept = abs(mu) > 1.96*se and mu*(1/temperature-1) < 0
    return dict(mean=mu, se=se, temperature=temperature if accept else 1., active=accept)


def evaluate(p, y, frozen):
    parts = np.array_split(np.random.RandomState(104869).permutation(len(y)), 2)
    decisions = []
    before, after = [], []
    for i, test in enumerate(parts):
        fit = parts[1-i]
        temp = frozen['halves'][i]
        decision = choose(p[fit], y[fit], temp)
        before.extend(nll(p[test], y[test], temp))
        after.extend(nll(p[test], y[test], decision['temperature']))
        decisions.append(decision)
    raw = float(nll(p, y, 1.).mean())
    assert abs(raw-frozen['raw']) < 1e-10
    assert abs(float(np.mean(before))-frozen['crossfit']) < 1e-10
    return dict(raw=raw, unguarded=float(np.mean(before)), guarded=float(np.mean(after)),
                halves=decisions, count=len(y))


def extract(stage):
    assert (stage/'QUEUE_FINISHED').exists() and not (stage/'QUEUE_FAILED').exists()
    host = json.loads((stage/'manifest.json').read_text())['host']
    results = {}
    for task in json.loads((stage/'protocol.json').read_text())['tasks']:
        if task['host'] != host:
            continue
        name = task['name']
        job = stage/'jobs'/f"{task['suite']}.{name}.fold3.sampled"
        assert (job/'COMPLETE').exists()
        d = job/'evidence'
        if len(json.loads((d/'combined.json').read_text())['classes']) == 2:
            continue
        frozen = json.loads((d/'temperature.json').read_text())
        with np.load(d/'validation.npz') as data:
            results[name] = evaluate(data['p'], data['y'], frozen)
    return dict(host=host, results=results)


def summarize(reports):
    from statistics import geometric_mean
    assert [r['host'] for r in reports] == ['ruthenium', 'copper', 'dysprosium']
    rows = {n: v for r in reports for n, v in r['results'].items()}
    assert len(rows) == sum(len(r['results']) for r in reports) == 16
    result = {}
    for key in ('raw', 'unguarded'):
        ratios = [r['guarded']/r[key] for r in rows.values()]
        wins = sum(r['guarded'] < r[key]-1e-8 for r in rows.values())
        losses = sum(r['guarded'] > r[key]+1e-8 for r in rows.values())
        result[key] = dict(wins=wins, losses=losses, ties=len(rows)-wins-losses,
                           ratio=geometric_mean(ratios), worst=max(ratios))
    raw = result['raw']
    result['passed'] = raw['wins'] > raw['losses'] and raw['ratio'] <= .99 and raw['worst'] <= 1.02
    result['active_halves'] = sum(a['active'] for r in rows.values() for a in r['halves'])
    return result


if __name__ == '__main__':
    print(json.dumps(summarize([json.loads(Path(p).read_text()) for p in sys.argv[1:]]),
                     indent=2, allow_nan=False))
