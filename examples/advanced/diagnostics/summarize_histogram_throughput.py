"""Paired TRAIN assessment and fit time at a fixed policy and rotated order."""
import json
from pathlib import Path
import sys

from run_histogram_throughput import jobs, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports):
    assert {r['host'] for r in reports} == set(queue.HOSTS)
    rows = {}
    for report in reports:
        assert [r['job'] for r in report['records']] == jobs(plan, report['host'])
        for r in report['records']:
            j = r['job']
            if r['status'] == 'valid':
                rows[j['task'], j['fold']] = r['results']
    results = {}
    for arm in ['bins', 'columns']:
        time = aggregate({key: value[arm]['fit']/value['plain']['fit'] for key, value in rows.items()})
        loss = aggregate({key: value[arm]['loss']/value['plain']['loss'] for key, value in rows.items()})
        passed = (len(rows) == 18 and time['value'] <= .9 and loss['value'] <= 1.002
                  and max(loss['tasks'].values()) <= 1.02)
        results[arm] = dict(time=time, loss=loss, passed=passed)
    return dict(valid=len(rows), results=results)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h127-histogram-throughput-plan.json').read_text())
    reports = [json.loads((folder/f'h127-{h}.json').read_text()) for h in queue.HOSTS]
    with (folder/'h127-summary.json').open('x') as out:
        json.dump(summarize(plan, reports), out, indent=2, allow_nan=False)
