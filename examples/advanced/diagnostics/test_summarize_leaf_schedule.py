import json
from pathlib import Path

import pytest

from summarize_leaf_schedule import summarize


def test_mechanism_and_cohort_checks():
    plan = json.loads((Path(__file__).resolve().parents[3]/
                       'docs/source/benchmarks/h63-leaf-schedule-plan.json').read_text())
    audits = []
    for i, host in enumerate(plan['hosts']):
        results = {}
        for j, t in enumerate(plan['tasks'][i::3]):
            n = 4000 if j < 5 else 15000
            structure = {}
            for name, limit, minimum in [('native', 31, 20), ('schedule', 16 if n == 4000 else 64, 20),
                                         ('minimum', 31, 3), ('joint', 16, 3)]:
                if n == 15000 and minimum == 3:
                    continue
                structure[name] = dict(limit=limit, minimum=minimum, median=limit, max_leaves=limit)
            scores = {a: .25 if a == 'schedule' else .3 for a in structure}
            results[t['name']] = dict(status='valid', metric='logloss' if j % 2 else '1-auc',
                                      scores=scores, structure=structure, train_rows=n,
                                      fit_rows=n-100, eval_rows=100)
        audits.append(dict(host=host, verified=1513, results=results))
    result = summarize(plan, audits)
    assert result['primary_passed'] and result['reduced'] == 15 and result['expanded'] == 24
    with pytest.raises(AssertionError):
        summarize(plan, audits[::-1])
    for audit in audits:
        for row in audit['results'].values():
            if row['train_rows'] > 5000:
                row['structure']['schedule'].update(median=31, max_leaves=31)
    assert not summarize(plan, audits)['primary_passed']
    row['structure']['schedule']['limit'] = 32
    with pytest.raises(AssertionError):
        summarize(plan, audits)
