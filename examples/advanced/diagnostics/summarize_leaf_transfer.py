"""H131 and H132. No external data or selection by assessment scores."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_leaf_transfer import jobs, policy, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports):
    assert len(reports) == 3 and {r['host'] for r in reports} == set(queue.HOSTS)
    ratios = {'joint': {}, 'selected': {}}
    cost = dict(plain=0, joint=0, selected=0)
    fits = chosen = 0
    for report in reports:
        assert [r['job'] for r in report['records']] == jobs(plan, report['host'])
        for r in report['records']:
            if r['status'] != 'valid':
                continue
            j, arms = r['job'], r['results']
            key = j['task'], j['fold']
            pick = policy(arms)
            assert pick == r['chosen'] and key not in ratios['joint']
            chosen += int(pick == 'joint')
            fits += r['fits']
            for name in ('plain', 'joint'):
                a = arms[name]
                pilots = a['initial']['budget'] + (a['extra'] or {}).get('budget', 0)
                cost[name] += pilots + a['actual']
                cost['selected'] += pilots
            cost['selected'] += arms[pick]['actual']
            for method, arm in (('joint', 'joint'), ('selected', pick)):
                ratios[method][key] = arms[arm]['loss']/arms['plain']['loss']
    result = dict(valid=len(ratios['joint']), selected_joint=chosen, fits=fits, nominal_rounds=cost)
    for method, values in ratios.items():
        scores = aggregate(values)
        tasks = scores['tasks']
        worst_loo = max(geometric_mean(x for k, x in tasks.items() if k != t) for t in tasks)
        passed = (len(values) == 33 and scores['value'] <= .99 and scores['wins'] > scores['losses']
                  and max(tasks.values()) <= 1.02 and worst_loo <= 1.)
        result[method] = dict(scores=scores, worst_leave_one_out=worst_loo, passed=passed)
    return result


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h131-leaf-transfer-plan.json').read_text())
    reports = [json.loads((folder/f'h131-{h}.json').read_text()) for h in queue.HOSTS]
    result = summarize(plan, reports)
    with (folder/'h131-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
