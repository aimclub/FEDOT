"""TRAIN ratios at equal wall limits, checking native row fractions."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_gradient_sampling import jobs


def summarize(plan, reports):
    assert len(reports) == 2 and {r['host'] for r in reports} == set(plan['hosts'])
    panel = {}
    for r in reports:
        assert [x['job'] for x in r['records']] == jobs(plan, r['host'])
        for x in r['records']:
            if x['status'] == 'valid':
                panel[x['job']['fold'], x['job']['side']] = x
    if len(panel) != 30:
        return dict(valid=len(panel), complete=False)
    for f in range(10):
        for arm in plan['arms']:
            for key in ['split', 'assessment_sha', 'n', 'k']:
                assert panel[f, arm][key] == panel[f, 'support'][key]
    result = dict(valid=30, complete=True)
    for arm in ['goss', 'uniform']:
        pairs = [(panel[f, arm], panel[f, 'support']) for f in range(10)]
        ratios = {key: geometric_mean(x[key]/y[key] for x, y in pairs) for key in ['loss', 'rounds', 'fit']}
        wins = sum(x['loss'] < y['loss'] for x, y in pairs)
        observed = all(x['stopped'] and y['stopped'] and min(x['rounds'], y['rounds']) > 10
                       and .2 <= (x['fraction'] or 0) <= .45 and .8 <= (y['fraction'] or 0) <= .9
                       for x, y in pairs)
        passed = observed and ratios['loss'] <= .99 and wins > 5 and ratios['rounds'] >= 1.1
        result[arm] = dict(passed=passed, observed=observed, wins=wins, **ratios)
    return result


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h136-gradient-sampling-plan.json').read_text())
    reports = [json.loads((folder/f'h136-{h}.json').read_text()) for h in plan['hosts']]
    result = summarize(plan, reports)
    with (folder/'h136-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
