"""Combine H150 validation transfer across hosts."""
import json
from pathlib import Path
import sys
from statistics import geometric_mean


def summarize(plan, reports):
    assert [r['host'] for r in reports] == plan['hosts']
    cases = {}
    for report in reports:
        for record in report['records']:
            j = record['job']
            key = (j['task'], j['fold'])
            assert key not in cases
            cases[key] = record['scaled']/record['raw']
    assert set(cases) == {(t, f) for t in plan['datasets'] for f in plan['folds']}
    assert len(cases) == plan['pairs']
    tasks = {t: geometric_mean(r for (name, _), r in cases.items() if name == t) for t in plan['datasets']}
    worst = max(geometric_mean(x for k, x in tasks.items() if k != t) for t in tasks)
    g = geometric_mean(tasks.values())
    wins = sum(r < 1 for r in cases.values())
    passed = g <= plan['target'] and worst <= plan['loo'] and max(tasks.values()) <= plan['guard']
    return dict(pairs=len(cases), tasks=tasks, ratio=g, wins=wins, worst_leave_one_out=worst,
                passed=passed and wins >= plan['min_wins'])


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h150-stopping-temperature-plan.json').read_text())
    reports = [json.loads((folder/f'h150-{h}.json').read_text()) for h in plan['hosts']]
    result = summarize(plan, reports)
    with (folder/'h150-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
