"""H148. Match H106 and H138 across two stored assessment splits, no training."""
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys


def load(folder, number, name):
    return json.loads((folder/f'h{number}-{name}.json').read_text())


def ratios(folder, number, plan, matched):
    result = {}
    tasks = {t['name']: t for t in plan['tasks']}
    for host in plan['hosts']:
        report = load(folder, number, host)
        assert report['host'] == host and len(report['manifest']) == 64
        for record in report['records']:
            job = record['job']
            key = job['task'], job['fold']
            t = tasks[key[0]]
            assert record['status'] == 'valid' and job['seed'] == plan['seed'] == 104732
            assert host == t['host'] and job['suite'] == t['suite'] and record['width'] == t['width']
            assert key not in result and key[1] in plan['folds']
            arms = record['results']
            plain, joint = (arms[a]['loss'] for a in ('plain', 'joint'))
            assert all(math.isfinite(x) and x > 0 for x in (plain, joint))
            result[key] = (joint/plain, record['n']+record['assess'], record['k'], record['assess'])
    assert set(result) == {(t, f) for t in tasks for f in plan['folds']}
    return {key: v for key, v in result.items() if key[1] in matched}


def evaluate(values):
    tasks = sorted({t for t, _ in values})
    means = {t: geometric_mean(v for (task, _), v in values.items() if t == task) for t in tasks}
    wins = sum(r < 1 for r in values.values())
    worst = max(geometric_mean(x for k, x in means.items() if k != t) for t in tasks)
    overall = geometric_mean(means.values())
    passed = overall <= .99 and worst <= 1 and max(means.values()) <= 1.02 and wins > len(values)/2
    return dict(ratio=overall, tasks=means, wins=wins, worst_leave_one_out=worst, passed=passed)


def compare(a, b):
    assert set(a) == set(b) and len(a) == 30
    for key in a:
        assert a[key][1:3] == b[key][1:3] and abs(a[key][3]-b[key][3]) <= 1
    x, y = [evaluate({k: v[0] for k, v in panel.items()}) for panel in [a, b]]
    stable = sorted(t for t, v in x['tasks'].items() if v < 1 and y['tasks'][t] < 1)
    return dict(h138=x, h143=y, stable_tasks=stable, matched=len(a),
                both_win=sum(max(a[k][0], b[k][0]) < 1 for k in a),
                passed=x['passed'] and y['passed'] and len(stable) >= 3)


def main(folder):
    a = load(folder, 138, 'near-full-leaves-plan')
    b = load(folder, 143, 'sampled-regularization-plan')
    for key in ('tasks', 'hosts', 'split_seed', 'secondary_split_seed', 'assess_part', 'inner_folds',
                'secondary_parts', 'wide', 'bins', 'joint'):
        assert a[key] == b[key]
    assert (a['secondary_part'], b['secondary_part']) == (0, 2)
    assert b['folds'] == [0, 1, 2, 5, 6, 8] and set(a['folds']) >= set(b['folds'])
    return compare(ratios(folder, 138, a, b['folds']), ratios(folder, 143, b, b['folds']))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    result = main(folder)
    with (folder/'h148-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
