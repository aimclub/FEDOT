"""Combine three terminal H155 audits after all 780 planned IDs have settled."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import geometric_mean, mean
import sys

from run_evolution_h106 import HOSTS, jobs, run_name


def summarize(plan, reports, pins):
    assert set(pins) == set(HOSTS) and [r['host'] for r in reports] == list(HOSTS)
    pairs = defaultdict(dict)
    counts = {arm: Counter() for arm in ('baseline', 'candidate')}
    for report in reports:
        host = report['host']
        assert report['manifest'] == pins[host]
        batch = jobs(plan, host)
        assert len(batch) == len(report['records']) == 260
        for expected, r in zip(batch, report['records']):
            assert all(r[k] == v for k, v in expected.items()) and r['job'] == run_name(expected)
            side = r['side']
            counts[side][r['status']] += 1
            if r['status'] == 'valid':
                counts[side]['tried'] += int(r['active'] > 0)
                counts[side]['returned'] += int(bool(r['selected']))
                counts[side]['extra_pilots'] += r['second']
                assert side == 'candidate' or (not r['selected'] and not r['active'])
                key = r['task'], r['fold']
                assert side not in pairs[key]
                pairs[key][side] = r
    rows = defaultdict(list)
    for (name, fold), sides in pairs.items():
        if len(sides) != 2:
            continue
        a, b = sides['baseline'], sides['candidate']
        assert all(a[k] == b[k] for k in ('label_digest', 'rows', 'metric', 'seed'))
        assert min(a['logloss'], b['logloss'], a['duration'], b['duration']) > 0
        rows[name].append(dict(fold=fold, ratio=b['logloss']/a['logloss'],
                               time=b['duration']/a['duration'], metric=a['metric'],
                               delta=b['reported']-a['reported']))
    if not rows:
        return dict(counts=counts, valid_pairs=0, passed=False)
    tasks = {}
    for task, results in rows.items():
        tasks[task] = dict(pairs=len(results), ratio=geometric_mean(r['ratio'] for r in results),
                           time=geometric_mean(r['time'] for r in results), metric=results[0]['metric'],
                           delta=mean(r['delta'] for r in results))
    n = sum(r['pairs'] for r in tasks.values())
    ratio = geometric_mean(r['ratio'] for r in tasks.values())
    auc = [r['delta'] for r in tasks.values() if r['metric'] == 'auc']
    multi = [r['ratio'] for r in tasks.values() if r['metric'] != 'auc']
    return dict(counts=counts, valid_pairs=n, tasks=tasks, ratio=ratio, wins=sum(r['ratio'] < 1 for r in tasks.values()),
                binary_auc_delta=mean(auc) if auc else None, multiclass_ratio=geometric_mean(multi) if multi else None,
                duration_ratio=geometric_mean(r['time'] for r in tasks.values()), passed=n == 390 and ratio <= .99)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h155-evolution-h106-plan.json').read_text())
    reports = [json.loads((folder/f'h155-{h}.json').read_text()) for h in HOSTS]
    pins = json.loads((folder/'h155-manifests.json').read_text())
    result = summarize(plan, reports, pins)
    with (folder/'h155-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
