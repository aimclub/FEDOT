"""Join three terminal H61 audits. No model selection or cross-fold comparisons."""
import json
from pathlib import Path
from statistics import median
import sys

from summarize_stack_capacity import paired


def summarize(plan, audits):
    rows, failed, sampled = {}, [], []
    assert len(audits) == 3 and plan['hypothesis'] == 'H61' and plan['folds'] == [2]
    for i, audit in enumerate(audits):
        assert audit['host'] == plan['hosts'][i] and audit['verified'] > 1500
        assert set(audit['results']) == {t['name'] for t in plan['tasks'][i::3]}
        for task, row in audit['results'].items():
            if row['status'] == 'failed':
                failed.append(task)
                continue
            assert row['status'] == 'valid' and set(row['scores']) == set(plan['arms'])
            assert row['metric'] in ('1-auc', 'logloss')
            rows[task] = row
            if all(row['roots'][n] for n in plan['arms']) and all(row['sampled'].values()):
                sampled.append(task)
    assert len(rows)+len(failed) == 39
    contrasts = [plan['primary'], *plan['secondary']]
    pairs = {f'{a} vs {b}': {metric: paired(rows, a, b, metric) for metric in ('1-auc', 'logloss')}
             for a, b in contrasts}
    fractions = {name: median(median(rows[t]['roots'][name])/rows[t]['fit_rows'] for t in sampled)
                 for name in plan['arms']} if sampled else {}
    mechanism = len(sampled) >= 32 and all(.80 <= fractions[n] <= .90 for n in ('rows', 'both'))
    primary = all(s['passed'] for s in pairs['rows vs native'].values())
    return dict(valid=len(rows), failed=failed, sampled=len(sampled), root_fraction=fractions,
                inconclusive_sampling=sorted(set(rows)-set(sampled)), mechanism_passed=mechanism,
                primary_passed=primary and mechanism, pairs=pairs)


if __name__ == '__main__':
    reports = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    plan = json.loads((reports/'h61-split-sampling-plan.json').read_text())
    audits = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(summarize(plan, audits), allow_nan=False, indent=2))
