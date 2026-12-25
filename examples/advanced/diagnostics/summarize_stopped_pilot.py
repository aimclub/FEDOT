"""Pair staged completions with frozen controls without changing the H116 report."""
import json
from pathlib import Path
import sys

from run_integrated_h106 import queue
from summarize_rate_transfer import aggregate


def summarize(reports, continued, endpoint):
    assert continued['host'] == 'dysprosium' and continued['verified'] == 1547
    assert endpoint['host'] == 'dysprosium' and endpoint['verified'] == 1543
    assert len(continued['records']) == 10 and all(r['status'] == 'failed' for r in continued['records'])
    rows = {(r['task'], r['fold'], r['side']): r for report in reports for r in report['records']}
    assert len(rows) == 780
    ratios, multi, additions = {}, {}, {}
    for (task, fold, side), candidate in rows.items():
        if side != 'candidate' or candidate['status'] != 'valid':
            continue
        control = rows[task, fold, 'baseline']
        if control['status'] == 'valid':
            ratios[task, fold] = candidate['logloss']/control['logloss']
            if control['k'] > 2:
                multi[task, fold] = ratios[task, fold]
    staged = []
    for r in endpoint['records']:
        task, fold = r['job']['task'], r['job']['fold']
        assert task == 'Dionis' and (task, fold) not in ratios
        failed = rows[task, fold, 'candidate']
        control = rows[task, fold, 'baseline']
        assert failed['status'] == 'failed' and control['status'] == 'valid'
        if r['status'] != 'valid':
            continue
        for key in ('k', 'split', 'train_sha'):
            assert r[key] == control[key] == failed['partial'][key]
        assert control['label_sha'] == r['label_sha'] and control['rows'] == r['rows']
        assert failed['wall'] < r['prior'] and r['job']['seed'] == control['seed']
        assert failed['partial']['retained'] == r['initial']
        ratio = r['logloss']/control['logloss']
        additions[task, fold] = multi[task, fold] = ratios[task, fold] = ratio
        staged.append(dict(fold=fold, ratio=ratio, baseline=control['logloss'], staged=r['logloss'],
                           prior=r['prior'], charged=r['duration']+r['prior'], rate=r['rate'],
                           horizon=r['horizon'], actual=r['actual']))
    return dict(staged=staged, additional=aggregate(additions),
                combined_descriptive=aggregate(ratios), mixed_multiclass=aggregate(multi))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    data = [json.loads((folder/f'h116-{h}.json').read_text()) for h in queue.HOSTS]
    continued = json.loads((folder/'h119-dysprosium.json').read_text())
    endpoint = json.loads((folder/'h121-dysprosium.json').read_text())
    with (folder/'h121-summary.json').open('x') as out:
        json.dump(summarize(data, continued, endpoint), out, indent=2, allow_nan=False)
