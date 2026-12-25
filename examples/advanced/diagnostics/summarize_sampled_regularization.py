"""Paired TRAIN cost assessment for the high-class panel."""
import json
from pathlib import Path
import sys

from run_sampled_regularization import jobs, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports):
    assert len(reports) == 3 and {r['host'] for r in reports} == set(queue.HOSTS)
    rows = {}
    fits = 0
    for report in reports:
        assert [r['job'] for r in report['records']] == jobs(plan, report['host'])
        for r in report['records']:
            if r['status'] == 'valid':
                j = r['job']
                key = j['task'], j['fold']
                assert key not in rows
                rows[key] = r['results']
                fits += r['fits']

    def compare(arm, control):
        return {k: aggregate({idx: v[arm][k]/v[control][k] for idx, v in rows.items() if arm in v})
                for k in ('loss', 'fit')}

    vs_joint = compare('sampled', 'joint')
    vs_plain = compare('sampled', 'plain')
    passed = (len(rows) == 30 and vs_joint['fit']['value'] <= .9 and vs_joint['loss']['value'] <= 1.002
              and vs_plain['loss']['value'] <= .99 and max(vs_joint['loss']['tasks'].values()) <= 1.02
              and max(vs_plain['loss']['tasks'].values()) <= 1.02)
    return dict(valid=len(rows), fits=fits, vs_joint=vs_joint, vs_plain=vs_plain, passed=passed)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h143-sampled-regularization-plan.json').read_text())
    reports = [json.loads((folder/f'h143-{h}.json').read_text()) for h in queue.HOSTS]
    result = summarize(plan, reports)
    with (folder/'h143-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
