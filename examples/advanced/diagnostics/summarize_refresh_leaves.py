"""Compare a native leaf refresh with a rebuilt booster and with the pilot."""
import json
from pathlib import Path
import sys

from run_refresh_leaves import jobs, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports, controls):
    assert len(reports) == 3 and {r['host'] for r in reports} == set(queue.HOSTS)
    rows = {}
    for report in reports:
        assert [r['job'] for r in report['records']] == jobs(plan, report['host'])
        for r in report['records']:
            if r['status'] != 'valid':
                continue
            j = r['job']
            key = j['task'], j['fold']
            a = controls[key]
            assert a['loss'] == r['loss']['rebuilt'] and a['horizon'] == r['rounds']
            assert a['fit'] == r['pilot_fit'] + r['replaced_fit']
            rows[key] = r
    if len(rows) < 15:
        return dict(valid=len(rows), passed=False)
    loss = aggregate({k: r['loss']['refresh']/r['loss']['rebuilt'] for k, r in rows.items()})
    pilot = aggregate({k: r['loss']['refresh']/r['loss']['pilot'] for k, r in rows.items()})
    cost = aggregate({k: (r['pilot_fit']+r['refresh_fit'])/controls[k]['fit'] for k, r in rows.items()})
    changed = sum(r['changes'] > 0 for r in rows.values())
    passed = (changed == 15 and cost['value'] <= .9 and loss['value'] <= 1.002
              and max(loss['tasks'].values()) <= 1.02 and pilot['value'] < 1.)
    return dict(valid=len(rows), loss=loss, vs_pilot=pilot, cost=cost, changed=changed, passed=passed)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h147-refresh-leaves-plan.json').read_text())
    reports = [json.loads((folder/f'h147-{h}.json').read_text()) for h in queue.HOSTS]
    controls = {(r['job']['task'], r['job']['fold']): r['results']['joint'] for h in queue.HOSTS
                for r in json.loads((folder/f'h138-{h}.json').read_text())['records']}
    result = summarize(plan, reports, controls)
    with (folder/'h147-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
