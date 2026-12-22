"""H88/H89. Replay early commitment or pilot omission with exact H78/H82 fits."""
import json
import math
from pathlib import Path
import sys

import numpy as np


def extract(stage, host, pin):
    """Read only TRAIN labels and the original fixed-rate pilot's prefix."""
    import run_nested_refit as original
    q = original.queue
    assert (stage / 'QUEUE_FINISHED').exists() and q.sha(stage / 'manifest.json') == pin
    assert q.verify(stage) == 1541
    plan = json.loads((stage / 'protocol.json').read_text())
    rows = []
    for job in original.jobs(plan, host):
        run = stage / 'jobs' / q.run_name(job)
        assert (run / 'COMPLETE').exists() and json.loads((run / 'STARTED').read_text())['job'] == job
        path = run / 'evidence'
        with np.load(path / 'partition.npz') as data:
            y = data['y']
            from nested_refit import partition
            train, assess = partition(y, job['part'])
            assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
            counts = np.bincount(y[train]).tolist()
        curve = json.loads((path / 'control-curve.json').read_text())
        rec = json.loads((path / 'control.json').read_text())
        assert 30 <= len(curve) <= 100 and rec['params']['learning_rate'] == .1
        rows.append(dict(job=job, counts=counts, prefix=curve[:30], budget=len(curve), split=rec['split']))
    return dict(host=host, sha=pin, rows=rows)


def decide(prefix, counts):
    assert len(prefix) == 30 and all(math.isfinite(x) and x > 0 for x in prefix)
    assert len(counts) >= 2 and all(isinstance(n, int) and n > 0 for n in counts)
    improving = all(a > b for a, b in zip(prefix[19:29], prefix[20:])) and prefix[-1] <= .99 * prefix[19]
    return dict(h88=30 if improving else None, h89=0 if min(counts) >= 1000 else None)


def evaluate(rows, policy):
    from summarize_rate_transfer import aggregate

    costs = dict(base=0, policy=0, base_trees=0, policy_trees=0)
    pairs, switches = {}, {}
    for task, group in rows.items():
        assert len(group) == 3 and {p['job']['part'] for p, _ in group} == {0, 1, 2}
        total = base = 0.
        switches[task] = []
        for p, r in group:
            assert p['job']['task'] == r['job']['task'] == task and p['job']['part'] == r['job']['part']
            assert len(p['counts']) == r['k'] and sum(p['counts']) == r['n']
            assert r['splits'][''] == p['split']
            c = r['cells']
            assert c['control']['budget'] == p['budget'] and c['fixed']['budget'] == 100
            assert c['control_refit']['budget'] == c['control']['rounds']
            decision = decide(p['prefix'], p['counts'])[policy]
            budget = p['budget'] + c['control_refit']['budget']
            chosen = c['control_refit'] if decision is None else c['fixed']
            charge = budget if decision is None else decision + 100
            if decision is not None:
                switches[task].append(p['job']['part'])
            for k, rounds in [('base', budget), ('policy', charge)]:
                costs[k] += rounds
                costs[k + '_trees'] += rounds * (1 if r['k'] == 2 else r['k'])
            total += r['assess'] * chosen['loss']
            base += r['assess'] * c['control_refit']['loss']
        pairs[task, 3] = total / base
    savings = 1 - costs['policy'] / costs['base']
    report = aggregate(pairs)
    passed = (len(pairs) == 38 and savings >= .1 and report['value'] <= 1.002 and max(pairs.values()) <= 1.02)
    return dict(switched=sum(map(len, switches.values())), switches=switches, costs=costs,
                savings=savings, result=report, passed=passed)


def summarize(root):
    from summarize_one_pass import summarize as verify

    assert not verify(root)['incomplete']
    plan = json.loads((root / 'h82-one-pass-plan.json').read_text())
    rows = {}
    for host, sha in zip(plan['hosts'], plan['h78_manifests']):
        data = json.loads((root / f'h88-{host}.json').read_text())
        assert data['host'] == host and data['sha'] == sha
        arms = json.loads((root / f'h82-{host}.json').read_text())['results']
        assert len(arms) == len(data['rows'])
        for p, r in zip(data['rows'], arms):
            rows.setdefault(p['job']['task'], []).append((p, r))
    assert len(rows) == 38
    return {k: evaluate(rows, k) for k in ('h88', 'h89')}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'
    print(json.dumps(summarize(root), allow_nan=False, indent=2))
