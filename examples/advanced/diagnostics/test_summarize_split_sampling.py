import json
from pathlib import Path

import pytest

from summarize_split_sampling import summarize


def test_gate_and_missing_hosts():
    plan = json.loads((Path(__file__).resolve().parents[3]/
                       'docs/source/benchmarks/h61-split-sampling-plan.json').read_text())
    audits = []
    for i, host in enumerate(plan['hosts']):
        results = {}
        for j, t in enumerate(plan['tasks'][i::3]):
            results[t['name']] = dict(status='valid', metric='logloss' if j % 2 else '1-auc',
                                      scores=dict(native=.3, rows=.25, xt=.4, both=.2),
                                      sampled=dict(rows=True, both=True), fit_rows=100,
                                      roots=dict(native=[100], rows=[85], xt=[100], both=[84]))
        audits.append(dict(host=host, verified=1512, results=results))
    assert summarize(plan, audits)['primary_passed']
    for row in audits[0]['results'].values():
        row['sampled']['rows'] = False
    result = summarize(plan, audits)
    assert not result['primary_passed'] and result['sampled'] == 26
    with pytest.raises(AssertionError):
        summarize(plan, audits[::-1])
