"""Cross-fit one scalar inverse temperature on stored multiclass TRAIN probabilities."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def loss(p, y):
    assert p.ndim == 2 and y.shape == (len(p),) and 0 <= y.min() <= y.max() < p.shape[1]
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    assert np.allclose(p.sum(1), 1, atol=1e-8, rtol=0)
    return float(-np.log(np.maximum(1e-15, p[np.arange(len(y)), y])).mean())


def scale(z, beta):
    ex = np.exp(beta * (z-z.max(1, keepdims=True)))
    return ex/ex.sum(1, keepdims=True)


def beta_for(z, y):
    true = z[np.arange(len(y)), y]
    low, high = .5, 2.
    if np.all(z == z[:, :1]):
        return 1.
    for _ in range(36):
        mid = (low+high)/2
        if np.sum((scale(z, mid)*z).sum(1)-true) < 0:
            low = mid
        else:
            high = mid
    return (low+high)/2


def crossfit(p, y, seed):
    loss(p, y)
    z = np.log(np.maximum(p, 1e-300))
    halves = np.array_split(np.random.RandomState(seed).permutation(len(p)), 2)
    result = np.empty_like(z)
    stats = []
    for i, test in enumerate(halves):
        cal = halves[1-i]
        beta = beta_for(z[cal], y[cal])
        result[test] = scale(z[test], beta)
        stats.append(dict(n=len(test), beta=beta, raw=loss(p[test], y[test]), scaled=loss(result[test], y[test])))
    assert np.array_equal(result.argmax(1), p.argmax(1))
    return result, stats


def source(folder, plan, host):
    stage = folder.with_name(plan['source'])
    report = folder.parent/plan['audit']
    assert [sha(stage/'manifest.json'), sha(report)] == plan['digests'][host]
    assert (stage/'QUEUE_FINISHED').exists()
    for path, digest in read(stage/'manifest.json')['files'].items():
        assert sha(stage/path) == digest
    data = read(report)
    assert data['host'] == host and data['manifest'] == plan['digests'][host][0]
    for r in data['records']:
        j = r['job']
        assert r['status'] == 'valid' and j['seed'] == 104732 and j['side'] == 'adaptive'
        assert j['task'] in plan['tasks'] and j['fold'] in plan['folds']
        name = f"{j['suite']}.{j['task']}.fold{j['fold']}.adaptive"
        run = stage/'jobs'/name
        assert (run/'COMPLETE').exists() and read(run/'STARTED')['job'] == j
        yield name, run/'evidence', r


def process(folder, plan, host, audit):
    from sklearn.model_selection import StratifiedKFold
    rows = []
    for name, old, r in source(folder, plan, host):
        with np.load(old/'partition.npz') as data:
            idx, y = data['assess'], data['y']
            ordered = list(StratifiedKFold(5, shuffle=True, random_state=104890).split(np.zeros(len(y)), y))
            assert np.array_equal(ordered[2][1], idx) and np.array_equal(ordered[2][0], data['train'])
        assert len(idx) == r['assess'] and len(np.unique(y)) == r['k']
        y = y[idx]
        arms = {}
        for arm in plan['arms']:
            file = old/(arm+'_refit.npz')
            with np.load(file) as data:
                assert np.array_equal(data['idx'], idx)
                p = data['p'].astype(float)
            assert p.shape == (len(idx), r['k'])
            raw = loss(p, y)
            assert abs(raw-r['results'][arm]['loss']) < 1e-11
            out = folder/(name+'.'+arm+'.npz')
            if audit:
                with np.load(out) as data:
                    assert np.array_equal(data['idx'], idx)
                    adjusted, betas = data['adjusted'], data['betas']
                stats = verify(p, y, plan['seed'], adjusted, betas)
            else:
                adjusted, stats = crossfit(p, y, plan['seed'])
                with out.open('xb') as f:
                    np.savez(f, idx=idx, adjusted=adjusted, betas=[r['beta'] for r in stats])
            arms[arm] = dict(raw=raw, scaled=loss(adjusted, y), parts=stats, source=sha(file), saved=sha(out))
        rows.append(dict(job=r['job'], split=sha(old/'partition.npz'), arms=arms))
    return rows


def verify(p, y, seed, adjusted, betas):
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp
    assert betas.shape == (2,) and np.array_equal(adjusted.argmax(1), p.argmax(1))
    order = np.arange(len(y))
    np.random.RandomState(seed).shuffle(order)
    split = (len(y)+1)//2
    z = np.log(np.clip(p, 1e-300, 1))
    parts = []
    for beta, test in zip(betas, (order[:split], order[split:])):
        cal = np.setdiff1d(np.arange(len(y)), test)
        assert .5 <= beta <= 2 and len(cal)+len(test) == len(y)

        def objective(b):
            logits = b*z[cal]
            return (logsumexp(logits, axis=1)-logits[np.arange(len(cal)), y[cal]]).mean()

        alt = minimize_scalar(objective, bounds=(.5, 2.), method='bounded', options={'xatol': 1e-9})
        assert alt.success and objective(beta) <= min(alt.fun, objective(1.))+1e-10
        expected = np.power(np.maximum(p[test], 1e-300), beta)
        expected /= expected.sum(1, keepdims=True)
        assert np.allclose(expected, adjusted[test], atol=1e-13, rtol=0)
        parts.append(dict(n=len(test), beta=float(beta), raw=loss(p[test], y[test]),
                          scaled=loss(adjusted[test], y[test])))
    return parts


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)


def main(action, host, pin):
    assert __debug__ and action in ('run', 'audit')
    folder = Path(__file__).resolve().parent
    t = time.monotonic()
    assert sha(folder/'manifest.json') == pin
    for name, digest in read(folder/'manifest.json').items():
        assert sha(folder/name) == digest
    plan = read(folder/'protocol.json')
    audit = action == 'audit'
    if not audit:
        utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        assert utc < plan['cutoff']
        save(folder/'STARTED', dict(host=host, utc=utc, manifest=pin))
    records = process(folder, plan, host, audit)
    seconds = time.monotonic()-t
    assert seconds <= plan['max_host_seconds']
    if audit:
        result = read(folder/'COMPLETE')
        assert result['records'] == records and result['seconds'] <= plan['max_host_seconds']
        assert read(folder/'STARTED')['manifest'] == pin
        save(folder/'independent.json', dict(host=host, manifest=pin, records=records,
                                             seconds=result['seconds'], audit_seconds=seconds))
    else:
        save(folder/'COMPLETE', dict(records=records, seconds=seconds))
    print(action, len(records), seconds)


if __name__ == '__main__':
    main(*sys.argv[1:])
