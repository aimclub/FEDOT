"""Summarize terminal H63/H64 audits, with fixed row-count strata."""
from bisect import bisect_left
import json
import math
from pathlib import Path
from statistics import median
import sys

from summarize_stack_capacity import paired


def compare(rows, a, b):
    return {metric: paired(rows, a, b, metric) for metric in ('1-auc', 'logloss')}


def summarize(plan, audits):
    assert plan['hypothesis'] == 'H63' and plan['folds'] == [3] and len(audits) == 3
    assert plan['thresholds'] == [5000, 10000, 20000, 50000, 100000, 300000]
    assert plan['leaves'] == [16, 32, 64, 32, 64, 128, 244]
    rows, failed = {}, []
    for i, audit in enumerate(audits):
        assert audit['host'] == plan['hosts'][i] and audit['verified'] > 1500
        assert set(audit['results']) == {t['name'] for t in plan['tasks'][i::3]}
        for task, r in audit['results'].items():
            if r['status'] == 'failed':
                failed.append(task)
                continue
            assert r['status'] == 'valid' and r['metric'] in ('1-auc', 'logloss')
            n = r['train_rows']
            assert n == r['fit_rows'] + r['eval_rows'] and n > 0
            limit = plan['leaves'][bisect_left(plan['thresholds'], n)]
            expected = {'native': (31, 20), 'schedule': (limit, 20)}
            if n <= 5000:
                expected.update(minimum=(31, 3), joint=(limit, 3))
            assert r['scores'].keys() == r['structure'].keys() == expected.keys()
            for name, (leaves, minimum) in expected.items():
                info = r['structure'][name]
                assert (info['limit'], info['minimum']) == (leaves, minimum)
                assert 1 <= info['median'] <= info['max_leaves'] <= leaves
                assert math.isfinite(r['scores'][name])
            rows[task] = r
    assert len(rows)+len(failed) == 39
    primary = compare(rows, 'schedule', 'native')
    small = {t: r for t, r in rows.items() if r['train_rows'] <= 5000}
    reduced = sum(r['structure']['schedule']['median'] < r['structure']['native']['median']
                  for r in small.values())
    expanded = sum(r['structure']['schedule']['max_leaves'] > 31 for r in rows.values()
                   if r['structure']['schedule']['limit'] >= 64)
    mechanism = len(rows) >= 32 and reduced >= 8 and expanded >= 8
    strata = {}
    for leaves in sorted(set(plan['leaves'])):
        group = {t: r for t, r in rows.items() if r['structure']['schedule']['limit'] == leaves}
        if group:
            strata[str(leaves)] = dict(n=len(group), paired=compare(group, 'schedule', 'native'),
                                       median_leaves={arm: median(r['structure'][arm]['median']
                                                                  for r in group.values())
                                                      for arm in ('native', 'schedule')})
    secondary = {f'{a} vs {b}': compare(small, a, b) for a, b in plan['small_secondary']['contrasts']}
    relaxed = sum(r['structure']['minimum']['max_leaves'] > r['structure']['native']['max_leaves']
                  for r in small.values())
    return dict(valid=len(rows), failed=failed, reduced=reduced, expanded=expanded,
                mechanism_passed=mechanism, primary=primary,
                primary_passed=mechanism and all(s['passed'] for s in primary.values()),
                strata=strata, small_tasks=len(small), relaxed_max_increased=relaxed, secondary=secondary)


if __name__ == '__main__':
    reports = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    plan = json.loads((reports/'h63-leaf-schedule-plan.json').read_text())
    print(json.dumps(summarize(plan, [json.loads(Path(p).read_text()) for p in sys.argv[1:]]),
                     allow_nan=False, indent=2))
