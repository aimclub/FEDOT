"""H112. Cross-fit a scalar intercept on stored binary TRAIN assessment probabilities."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score


PINS = {'support-transfer-20261222': ('75292e4aee83f0b18c478961940c5f9d04c76a7595d9b293f81ddb037426812a', 1551),
        'rare-horizon-20261223': ('1bb6a81aaae564f91a735fec96e7ba9560ce72e81b6f9b7c1cb77826f4c3637a', 1566)}


def parts(n):
    order = np.random.RandomState(104912).permutation(n)
    return order[::2], order[1::2]


def offset(z, y):
    if not 0 < y.sum() < len(y):
        raise ValueError('Both classes required')
    lo, hi = -64., 64.
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(z + mid).sum() < y.sum():
            lo = mid
        else:
            hi = mid
    answer = (lo + hi) / 2
    assert abs(expit(z + answer).mean() - y.mean()) < 1e-12
    return answer


def crossfit(q, y):
    from scipy.optimize import brentq
    z = logit(np.clip(q, 1e-15, 1 - 1e-15))
    a, b = parts(len(y))
    out = np.empty_like(z)
    records = []
    for train, test in ((a, b), (b, a)):
        assert not np.intersect1d(train, test).size
        value = offset(z[train], y[train])
        other = brentq(lambda x: np.mean(1 / (1 + np.exp(-z[train] - x))) - y[train].mean(), -64, 64)
        assert abs(other - value) < 1e-10
        out[test] = expit(z[test] + value)
        records.append(dict(calibration=len(train), evaluation=len(test), positives=int(y[train].sum()),
                            predicted=float(q[train].mean()), offset=value,
                            train_sha=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()))
    return out, records


def metrics(q, y):
    loss = -np.log(np.clip(np.where(y, q, 1 - q), 1e-15, 1.))
    return dict(loss=float(loss.mean()), rare_loss=float(loss[y].mean()), common_loss=float(loss[~y].mean()),
                auc=float(roc_auc_score(y, q)), ap=float(average_precision_score(y, q)),
                predicted=float(q.mean()))


def extract(stage):
    import run_rare_horizon as rare
    assert stage.name == 'rare-horizon-20261223'
    queue = rare.queue
    for name, (pin, count) in PINS.items():
        path = stage.with_name(name)
        assert queue.sha(path / 'manifest.json') == pin and queue.verify(path) == count
        assert (path / 'QUEUE_FINISHED').exists()
    plan = json.loads((stage / 'protocol.json').read_text())
    rows = []
    for job in rare.jobs(plan, 'ruthenium'):
        joint = stage / 'jobs' / queue.run_name(job)
        plain = rare.matched.pilot(stage, job)
        with np.load(joint / 'evidence/partition.npz') as data, np.load(plain / 'evidence/partition.npz') as old:
            assert all(np.array_equal(old[k], data[k]) for k in ('y', 'train', 'assess'))
            idx = data['assess']
            assert not np.intersect1d(idx, data['train']).size
            counts = np.bincount(data['y'][data['train']])
            assert len(counts) == 2 and min(counts) * 20 < sum(counts)
            minority = int(counts.argmin())
            y = data['y'][idx] == minority
        arms = {}
        for label, run, filename in [('plain', plain, 'control_refit'), ('joint', joint, 'joint_refit')]:
            assert (run / 'COMPLETE').exists()
            path = run / 'evidence' / (filename + '.npz')
            with np.load(path) as data:
                assert np.array_equal(data['idx'], idx)
                p = data['p'].astype(float)
                assert p.shape == (len(y), 2) and (p >= 0).all() and (p <= 1).all()
                assert np.max(np.abs(p.sum(1) - 1)) < 1e-12
            q = p[:, minority]
            adjusted, records = crossfit(q, y)
            arms[label] = dict(raw=metrics(q, y), calibrated=metrics(adjusted, y),
                               records=records, sha=queue.sha(path))
        rows.append(dict(task=job['task'], fold=job['fold'], n=len(y), positives=int(y.sum()), arms=arms))
    return dict(pins=PINS, rows=rows)


def summarize(root):
    from summarize_rate_transfer import aggregate

    raw = json.loads((root / 'h112-ruthenium.json').read_text())
    assert raw['pins'] == {k: list(v) for k, v in PINS.items()}
    earlier = json.loads((root / 'h101-ruthenium.json').read_text())
    refs = {(r['job']['task'], r['job']['fold']): r for r in earlier['results']}
    pairs = {}
    for row in raw['rows']:
        key = row['task'], row['fold']
        old = refs.pop(key)
        assert row['n'] == old['assess']
        pairs[key] = row['arms']
        for arm, prev in [('plain', 'control_refit'), ('joint', 'joint_refit')]:
            item = pairs[key][arm]
            assert sum(x['positives'] for x in item['records']) == row['positives'] == old['detail'][prev]['rare_count']
            assert all(x['calibration'] + x['evaluation'] == row['n'] for x in item['records'])
            assert abs(item['raw']['loss'] - old['cells'][prev]['loss']) < 1e-10
            for metric in ('rare_loss', 'common_loss', 'auc', 'ap'):
                assert abs(item['raw'][metric] - old['detail'][prev][metric]) < 1e-10
            assert all(math.isfinite(x) for x in item['calibrated'].values())
    assert not refs and len(pairs) == 18

    def compare(arm, base, mode):
        result = {}
        for metric in ('loss', 'rare_loss', 'common_loss', 'auc', 'ap'):
            diff = metric in ('auc', 'ap')
            values = {}
            for key, data in pairs.items():
                a, b = data[arm]['calibrated'][metric], data[base][mode][metric]
                values[key] = a - b if diff else a / b
            result[metric] = aggregate(values, difference=diff)
        return result

    main = compare('joint', 'plain', 'raw')
    effect = compare('joint', 'joint', 'raw')
    passed = (main['loss']['value'] <= .99 and main['loss']['wins'] == 2
              and max(main['rare_loss']['tasks'].values()) <= 1.02 and effect['loss']['value'] <= 1.)
    return dict(vs_plain=main, vs_joint=effect, calibrated_pair=compare('joint', 'plain', 'calibrated'),
                plain_effect=compare('plain', 'plain', 'raw'), passed=passed)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
