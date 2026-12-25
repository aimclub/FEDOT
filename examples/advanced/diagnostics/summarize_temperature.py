"""Combine H149 assessment pairs with equal task weight."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys


def summarize(plan, reports):
    assert [r['host'] for r in reports] == plan['hosts']
    cases = {}
    for report in reports:
        for record in report['records']:
            j = record['job']
            key = (j['task'], j['fold'])
            assert key not in cases
            cases[key] = record['arms']
    assert set(cases) == {(t, f) for t in plan['tasks'] for f in plan['folds']}
    assert len(cases) == plan['pairs']
    summary = {}
    for arm in plan['arms']:
        ratios = {k: a[arm]['scaled']/a[arm]['raw'] for k, a in cases.items()}
        tasks = {t: geometric_mean(r for (name, _), r in ratios.items() if name == t) for t in plan['tasks']}
        worst = max(geometric_mean(x for k, x in tasks.items() if k != t) for t in tasks)
        g = geometric_mean(tasks.values())
        wins = sum(r < 1 for r in ratios.values())
        sharper = sum(p['beta'] > 1 for a in cases.values() for p in a[arm]['parts'])
        passed = g <= plan['target'] and worst <= plan['loo'] and max(tasks.values()) <= plan['guard']
        summary[arm] = dict(tasks=tasks, ratio=g, wins=wins, sharper=sharper, worst_leave_one_out=worst,
                            passed=passed and wins >= plan['min_wins'])
    return dict(pairs=len(cases), arms=summary, passed=summary[plan['primary']]['passed'])


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h149-cross-temperature-plan.json').read_text())
    reports = [json.loads((folder/f'h149-{h}.json').read_text()) for h in plan['hosts']]
    result = summarize(plan, reports)
    with (folder/'h149-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
