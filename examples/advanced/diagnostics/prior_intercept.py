"""H113/H114. Unlabeled calibration batches and fixed-shift sensitivity."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from rare_calibration import PINS, metrics, parts


def adjust(q, prevalence):
    """No assessment labels in the signature. Each row uses only the other batch for calibration."""
    assert 0 < prevalence < 1 and np.isfinite(q).all() and q.ndim == 1
    assert q.min() >= 0 and q.max() <= 1
    z = logit(np.clip(q, 1e-15, 1 - 1e-15))
    a, b = parts(len(q))
    out = np.empty_like(z)
    records = []
    for train, test in ((a, b), (b, a)):
        delta = brentq(lambda x: expit(z[train] + x).mean() - prevalence, -64, 64)
        assert abs(np.mean(1 / (1 + np.exp(-z[train] - delta))) - prevalence) < 1e-12
        out[test] = expit(z[test] + delta)
        records.append(dict(offset=delta, train_sha=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()))
    return out, records


def extract(stage):
    import run_rare_horizon as rare
    queue = rare.queue
    assert stage.name == 'rare-horizon-20261223'
    for name, (pin, count) in PINS.items():
        path = stage.with_name(name)
        assert queue.sha(path / 'manifest.json') == pin and queue.verify(path) == count
        assert (path / 'QUEUE_FINISHED').exists()
    plan = json.loads((stage / 'protocol.json').read_text())
    rows = []
    for job in rare.jobs(plan, 'ruthenium'):
        run = stage / 'jobs' / queue.run_name(job)
        assert (run / 'COMPLETE').exists()
        folder = run / 'evidence'
        with np.load(folder / 'partition.npz') as data:
            idx = data['assess']
            assert not np.intersect1d(idx, data['train']).size
            counts = np.bincount(data['y'][data['train']])
            assert len(counts) == 2 and min(counts) * 20 < sum(counts)
        path = folder / 'joint_refit.npz'
        with np.load(path) as data:
            assert np.array_equal(data['idx'], idx)
            q = data['p'][:, counts.argmin()].astype(float)
        calibrated, records = adjust(q, min(counts) / sum(counts))
        with np.load(folder / 'partition.npz') as data:
            y = data['y'][idx] == counts.argmin()
        rows.append(dict(task=job['task'], fold=job['fold'], counts=counts.tolist(),
                         sha=queue.sha(path), records=records, calibrated=metrics(calibrated, y)))
    return dict(pins=PINS, rows=rows)


def weighted_loss(metric, odds, scale):
    assert odds > 0 and scale > 0
    return (metric['rare_loss'] * odds * scale + metric['common_loss']) / (1 + odds * scale)


def summarize(root):
    from summarize_rate_transfer import aggregate

    def load(n):
        r = json.loads((root / f'h{n}-ruthenium.json').read_text())
        assert r['pins'] == {k: list(v) for k, v in PINS.items()}
        pairs = {(x['task'], x['fold']): x for x in r['rows']}
        assert len(pairs) == len(r['rows']) == 18
        return pairs

    old, new = load(112), load(113)
    assert old.keys() == new.keys()
    counts = {(t, f['fold']): r['counts'] for f in json.loads((root / 'h90-ruthenium.json').read_text())
              for t, r in f['results'].items()}
    cases = {}
    for key, r in new.items():
        o = old[key]
        plain, joint = o['arms']['plain'], o['arms']['joint']
        assert r['counts'] == counts[key] and r['sha'] == joint['sha']
        assert [x['train_sha'] for x in r['records']] == [x['train_sha'] for x in joint['records']]
        odds = o['positives'] / (o['n'] - o['positives'])
        arms = dict(plain=plain['raw'], joint=joint['raw'], labeled=joint['calibrated'], prior=r['calibrated'])
        assert all(abs(weighted_loss(v, odds, 1) - v['loss']) < 1e-12 for v in arms.values())
        cases[key] = arms, odds

    def compare(other, metric):
        diff = metric in ('auc', 'ap')
        paired = {}
        for key, (arms, odds) in cases.items():
            a, b = arms['prior'][metric], arms[other][metric]
            paired[key] = a - b if diff else a / b
        return aggregate(paired, difference=diff)

    def stress(arm, scale):
        return aggregate({key: weighted_loss(v[arm], p, scale) / weighted_loss(v['joint'], p, scale)
                          for key, (v, p) in cases.items()})

    ratios = {name: compare(name, 'loss') for name in ('plain', 'joint', 'labeled')}
    detail = {m: compare('plain', m) for m in ('rare_loss', 'common_loss', 'ap', 'auc')}
    sensitivity = {a: {str(s): stress(a, s) for s in (.5, 1, 2)} for a in ('prior', 'labeled')}
    robust = {a: all(r['value'] <= 1.002 and max(r['tasks'].values()) <= 1.02 for r in results.values())
              for a, results in sensitivity.items()}
    passed = (ratios['plain']['value'] <= .99 and ratios['plain']['wins'] == 2
              and max(detail['rare_loss']['tasks'].values()) <= 1.02 and ratios['joint']['value'] <= 1.)
    return dict(h113=ratios, detail=detail, h114=sensitivity, h113_passed=passed, h114_passed=robust)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
