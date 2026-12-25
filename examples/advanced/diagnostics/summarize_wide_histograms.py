"""Paired TRAIN cost assessment for the wide-feature panel."""
import json
from pathlib import Path
import sys

from run_wide_histograms import jobs, queue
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

    wide = compare('bins', 'plain')
    joint = compare('both', 'joint')
    total = compare('both', 'plain')
    for cell, n in [(wide, 32), (joint, 8)]:
        cell['passed'] = (cell['loss']['pairs'] == n and cell['loss']['value'] <= 1.002
                          and max(cell['loss']['tasks'].values()) <= 1.02 and cell['fit']['value'] <= .9)
    h135 = joint['passed'] and total['loss']['value'] <= .99 and max(total['loss']['tasks'].values()) <= 1.02
    return dict(valid=len(rows), fits=fits, bins_vs_plain=wide, both_vs_joint=joint, both_vs_plain=total,
                h134=wide['passed'], h135=h135)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h134-wide-histograms-plan.json').read_text())
    reports = [json.loads((folder/f'h134-{h}.json').read_text()) for h in queue.HOSTS]
    result = summarize(plan, reports)
    with (folder/'h134-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
