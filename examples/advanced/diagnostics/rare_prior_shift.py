"""H115. Estimate a target prior from a separate unlabeled batch under simulated label shift."""
from pathlib import Path
import json
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

SCALES = (.5, 1, 2)


def solve(q, prior):
    """Maximize the binary mixture likelihood using predicted probabilities only."""
    assert 0 < prior < 1 and len(q) and np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
    pos = q / prior
    neg = (1 - q) / (1 - prior)
    if np.max(np.abs(pos - neg)) < 1e-12:
        return prior

    def gradient(value):
        return np.mean((pos - neg) / (value * pos + (1 - value) * neg))

    left, right = 1e-15, 1 - 1e-15
    if gradient(left) <= 0:
        return left
    if gradient(right) >= 0:
        return right
    return brentq(gradient, left, right, xtol=1e-15)


def simulate(idx, y, scale):
    """Labels only specify simulated availability. The estimator receives unordered scores."""
    assert scale in SCALES
    if scale == 1:
        return idx
    cut = idx[y[idx] == (scale < 1)]
    return idx[~np.isin(idx, cut[::2])]


def replay(q, y, prior):
    z = logit(np.clip(q, 1e-15, 1 - 1e-15))
    pieces = np.array_split(np.random.RandomState(104915).permutation(len(y)), 3)
    result = {}
    for scale in SCALES:
        fixed = np.empty_like(z)
        adjusted = np.empty_like(z)
        estimates = []
        for i, test in enumerate(pieces):
            calibration = pieces[(i + 1) % 3]
            batch = simulate(pieces[(i + 2) % 3], y, scale)
            assert not np.intersect1d(test, np.r_[batch, calibration]).size
            assert not np.intersect1d(batch, calibration).size
            delta = brentq(lambda x: expit(z[calibration] + x).mean() - prior, -64, 64)
            inferred = solve(expit(z[batch] + delta), prior)
            estimates.append(dict(batch=len(batch), target=float(inferred), offset=float(delta)))
            fixed[test] = expit(z[test] + delta)
            adjusted[test] = expit(z[test] + delta + logit(inferred) - logit(prior))

        def errors(pred):
            v = -np.log(np.clip(np.where(y, pred, 1 - pred), 1e-15, 1))
            return dict(rare=float(v[y].mean()), common=float(v[~y].mean()),
                        loss=float(np.average(v, weights=np.where(y, scale, 1.))))

        result[str(scale)] = dict(estimates=estimates, raw=errors(q), fixed=errors(fixed), shifted=errors(adjusted))
    return result


def extract(stage):
    import run_rare_horizon as rare
    q = rare.queue
    assert stage.name == 'rare-horizon-20261223' and q.verify(stage) == 1566
    assert q.sha(stage / 'manifest.json') == '1bb6a81aaae564f91a735fec96e7ba9560ce72e81b6f9b7c1cb77826f4c3637a'
    assert (stage / 'QUEUE_FINISHED').exists()
    rows = []
    for job in rare.jobs(json.loads((stage / 'protocol.json').read_text()), 'ruthenium'):
        source = stage / 'jobs' / q.run_name(job) / 'evidence'
        with np.load(source / 'partition.npz') as data, np.load(source / 'joint_refit.npz') as pred:
            idx = data['assess']
            assert np.array_equal(idx, pred['idx']) and not np.intersect1d(idx, data['train']).size
            counts = np.bincount(data['y'][data['train']])
            assert len(counts) == 2 and min(counts) * 20 < sum(counts)
            y = data['y'][idx] == counts.argmin()
            scores = pred['p'][:, counts.argmin()].astype(float)
        results = replay(scores, y, min(counts) / sum(counts))
        rows.append(dict(task=job['task'], fold=job['fold'], results=results, counts=counts.tolist(),
                         sha=q.sha(source / 'joint_refit.npz')))
    return dict(rows=rows)


def summarize(root):
    from summarize_rate_transfer import aggregate

    def load(n):
        rows = json.loads((root / f'h{n}-ruthenium.json').read_text())['rows']
        data = {(r['task'], r['fold']): r for r in rows}
        assert len(data) == len(rows) == 18
        return data

    labels, previous, current = [load(n) for n in (112, 113, 115)]
    assert labels.keys() == previous.keys() == current.keys()
    summary = {}
    for scale in SCALES:
        values = {name: {} for name in ('shift_vs_raw', 'fixed_vs_raw', 'shift_vs_fixed')}
        for key, row in current.items():
            assert row['sha'] == previous[key]['sha'] and row['counts'] == previous[key]['counts']
            v = row['results'][str(scale)]
            assert len(v['estimates']) == 3 and all(0 < x['target'] < 1 for x in v['estimates'])
            positives, n = labels[key]['positives'], labels[key]['n']
            for name in ('raw', 'shifted', 'fixed'):
                c = v[name]
                a, b = positives * scale, n - positives
                assert abs(c['loss'] - (c['rare'] * a + c['common'] * b) / (a + b)) < 1e-12
            original = labels[key]['arms']['joint']['raw']
            assert all(abs(v['raw'][k] - original[k + '_loss']) < 1e-12 for k in ('rare', 'common'))
            raw, fixed, shifted = [v[k]['loss'] for k in ('raw', 'fixed', 'shifted')]
            assert all(math.isfinite(x) and x > 0 for x in (raw, fixed, shifted))
            values['shift_vs_raw'][key] = shifted / raw
            values['fixed_vs_raw'][key] = fixed / raw
            values['shift_vs_fixed'][key] = shifted / fixed
        summary[str(scale)] = {k: aggregate(v) for k, v in values.items()}
    ratios = [r['shift_vs_raw'] for r in summary.values()]
    passes = (all(r['value'] <= 1.002 and max(r['tasks'].values()) <= 1.02 for r in ratios)
              and summary['0.5']['shift_vs_fixed']['wins'] == 2)
    return dict(scenarios=summary, passed=passes)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
