"""Estimate the pilot calibration effect and the fit cost of retaining it."""
import json
from pathlib import Path
import sys
from statistics import geometric_mean


def summarize(plan, reports):
    assert [r['host'] for r in reports] == plan['hosts']
    cases = {}
    for report in reports:
        for record in report['records']:
            j = record['job']
            key = (j['task'], j['fold'])
            assert key not in cases
            cases[key] = record
    assert set(cases) == {(t, f) for t in plan['datasets'] for f in plan['folds']}
    assert len(cases) == plan['pairs']

    def stats(ratio):
        values = {k: ratio(v['assessments']['initial'], v['assessments']['refit'], v) for k, v in cases.items()}
        tasks = {t: geometric_mean(r for (name, _), r in values.items() if name == t) for t in plan['datasets']}
        return dict(ratio=geometric_mean(tasks.values()), tasks=tasks, wins=sum(r < 1 for r in values.values()))

    pilot = stats(lambda p, r, v: p['scaled']/p['raw'])
    refit = stats(lambda p, r, v: r['scaled']/r['raw'])
    interaction = stats(lambda p, r, v: (p['scaled']/p['raw'])/(r['scaled']/r['raw']))
    retained = stats(lambda p, r, v: p['scaled']/r['raw'])
    cost = stats(lambda p, r, v: v['pilot_fit']/(v['pilot_fit']+v['refit_fit']))
    same_model = (pilot['ratio'] < 1 and interaction['ratio'] < 1
                  and interaction['wins'] >= plan['min_wins']
                  and sum(x < 1 for x in interaction['tasks'].values()) >= plan['min_tasks'])
    keep = (retained['ratio'] <= plan['retained_limit'] and max(retained['tasks'].values()) <= plan['guard']
            and cost['ratio'] <= plan['retained_cost'])
    return dict(pairs=len(cases), pilot=pilot, refit=refit, interaction=interaction,
                retained=retained, cost=cost, h151=same_model, h152=keep)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    plan = json.loads((folder/'h151-pilot-temperature-plan.json').read_text())
    reports = [json.loads((folder/f'h151-{h}.json').read_text()) for h in plan['hosts']]
    result = summarize(plan, reports)
    with (folder/'h151-summary.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
