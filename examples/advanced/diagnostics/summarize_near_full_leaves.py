"""Assess H138 transfer after recomputing the schedule at near-full size."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_near_full_leaves import jobs, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports):
    assert len(reports) == 3 and {r['host'] for r in reports} == set(queue.HOSTS)
    rows = {}
    counts = dict(plain=0, joint=0)
    fits = 0
    for report in reports:
        assert [r['job'] for r in report['records']] == jobs(plan, report['host'])
        for r in report['records']:
            if r['status'] != 'valid':
                continue
            job = r['job']
            key = job['task'], job['fold']
            assert key not in rows
            rows[key] = r['results']
            fits += r['fits']
            for name, result in r['results'].items():
                counts[name] += int(result['extra'] is not None)
    if len(rows) != 45:
        return dict(valid=len(rows), passed=False)
    ratios = {key: aggregate({idx: v['joint'][key]/v['plain'][key] for idx, v in rows.items()})
              for key in ('loss', 'fit')}
    loss = ratios['loss']
    tasks = loss['tasks']
    worst = max(geometric_mean(x for k, x in tasks.items() if k != t) for t in tasks)
    passed = (loss['value'] <= .99 and loss['wins'] > loss['losses']
              and max(tasks.values()) <= 1.02 and worst <= 1.)
    return dict(valid=len(rows), fits=fits, second_pilots=counts, worst_leave_one_out=worst,
                passed=passed, **ratios)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h138-near-full-leaves-plan.json').read_text())
    reports = [json.loads((folder/f'h138-{h}.json').read_text()) for h in queue.HOSTS]
    result = summarize(plan, reports)
    with (folder/'h138-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
