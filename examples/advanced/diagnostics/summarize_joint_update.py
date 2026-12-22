"""Paired TRAIN assessment and rates for the joint update safeguards."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate, expected_rate


def compare(tasks, a, b, suffix):
    pairs = {}
    for task, rows in tasks.items():
        def loss(arm):
            return sum(r['assess'] * r['cells'][arm + suffix]['loss'] for r in rows)

        if a in rows[0]['cells']:
            pairs[task, 3] = loss(a) / loss(b)
    result = aggregate(pairs)
    if suffix and result:
        result['passed'] = (len(pairs) == (4 if a == 'uncapped' else 5) and result['value'] <= .99
                            and result['wins'] > result['losses'] and max(pairs.values()) <= 1.02)
    return result


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    plan = read('h86-joint-update-plan.json')
    tasks, failures, count = {}, [], 0
    for host in plan['hosts']:
        data = read(f'h86-{host}.json')
        old = {(r['job']['task'], r['job']['part']): r for r in read(f'h80-{host}.json')['results']}
        assert data['host'] == host and data['verified'] == 1551
        names = {t['name'] for t in plan['tasks'] if t['host'] == host}
        assert len(data['results']) == 3 * len(names)
        for t in sorted(names):
            rows = [r for r in data['results'] if r['job']['task'] == t]
            assert len(rows) == 3 and {r['job']['part'] for r in rows} == {0, 1, 2}
            if t not in data['complete']:
                failures.append(t)
                continue
            for r in rows:
                ref = old[t, r['job']['part']]
                assert r['status'] == ref['status'] == 'valid' and r['k'] >= 10
                assert all(r[k] == ref[k] for k in ('n', 'k', 'assess', 'splits'))
                assert all(r['cells'][k] == v for k, v in ref['cells'].items())
                leaves = plan['leaves'][sum(r['n'] > x for x in plan['thresholds'])]
                rate = expected_rate(plan, dict(n=r['n'], leaves=leaves, split=r['splits']['']))
                arms = dict(joint=.1)
                if rate != .1:
                    arms['uncapped'] = rate
                assert set(r['cells']) - set(ref['cells']) == set(arms) | {a + '_refit' for a in arms}
                for arm, eta in arms.items():
                    stop, full = r['cells'][arm], r['cells'][arm + '_refit']
                    assert 0 < full['rounds'] <= full['budget'] == stop['rounds'] <= stop['budget'] <= 100
                    assert all(c['rate'] == eta and math.isfinite(c['loss']) and c['loss'] > 0 for c in (stop, full))
                    count += 2
            assert len({len(r['cells']) for r in rows}) == 1
            tasks[t] = rows
    if not failures:
        assert len(tasks) == 5 and count == plan['expected_fits']
    out = dict(incomplete=failures, new_fits_in_complete_tasks=count)
    for a, b in [('joint', 'smooth'), ('joint', 'bounded'), ('joint', 'baseline'), ('uncapped', 'joint')]:
        out[a + '_vs_' + b] = dict(refit=compare(tasks, a, b, '_refit'), stopped=compare(tasks, a, b, ''))
    out['h86_passed'] = not failures and all(out['joint_vs_' + b]['refit']['passed'] for b in ('bounded', 'smooth'))
    out['h87_passed'] = not failures and out['uncapped_vs_joint']['refit']['passed']
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
