"""Aggregate independent TRAIN assessments after verifying order and no duplicate fits."""
import json
import math
from pathlib import Path

from summarize_full_train_transfer import index
from summarize_rate_transfer import aggregate, group


def checked(row, ref):
    assert row['status'] == ref['status'] == 'valid' and 0 < row['seconds'] <= 3600
    d, k, n = row['decision'], row['k'], row['n']
    assert k == ref['k'] == len(d['counts']) and n == sum(d['counts'])
    assert n + row['assess'] == ref['n'] + ref['assess']
    assert abs(row['assess'] - ref['assess']) <= 1
    assert row['splits']['_refit'][0][0] == n and row['splits']['_refit'][1] == [0, None]
    assert sum(x[0] for x in row['splits']['']) == n and row['splits'][''][1][0] > 0
    assert d['skip'] == all(count >= math.ceil(1000 / .85) for count in d['counts'])
    assert d['high'] == (k >= 10) and d['rare'] == (k == 2 and min(d['counts']) / n < .05)
    assert d['chosen'] == ('joint' if k >= 10 else 'fixed' if d['skip'] else 'control')
    c = row['cells']
    assert ('joint' in c) == (d['rare'] or d['high'])
    assert ('fixed_refit' in c) == d['skip']
    expected = ['control', 'control_refit']
    if d['high']:
        expected[:0] = ['joint', 'joint_refit']
    if d['skip']:
        expected.insert(0 if not d['high'] else len(expected), 'fixed_refit')
        assert c['fixed_refit']['budget'] == 100
    if d['rare']:
        expected.extend(['joint', 'joint_refit'])
    assert set(expected) == c.keys()
    shared = d['skip'] and c['control']['rounds'] == 100
    aliases = {}
    if shared:
        first, second = ('control_refit', 'fixed_refit') if d['high'] else ('fixed_refit', 'control_refit')
        assert c[first] == c[second]
        aliases[second] = first
        expected.remove(second)
    assert row['fit_order'] == expected and row['aliases'] == aliases
    for name, cell in c.items():
        assert 0 < cell['rounds'] <= cell['budget'] <= 100 and 0 < cell['fit_seconds'] <= 3240
        assert math.isfinite(cell['loss']) and cell['loss'] > 0
        if name in ('control', 'joint'):
            assert cell['rounds'] == c[name + '_refit']['budget']


def arm_cost(row, arm):
    names = [arm + '_refit'] if arm == 'fixed' else [arm, arm + '_refit']
    cells = row['cells']
    rounds = sum(cells[n]['budget'] for n in names)
    return dict(loss=cells[names[-1]]['loss'], rounds=rounds,
                trees=rounds * (1 if row['k'] == 2 else row['k']),
                seconds=sum(cells[n]['fit_seconds'] for n in names))


def compare(rows, left, right, cohort='all'):
    ratios = {}
    costs = {k: dict(rounds=0, trees=0, seconds=0.) for k in ('candidate', 'base')}
    for key, row in rows.items():
        d = row['decision']
        if cohort != 'all' and not d[cohort]:
            continue
        arms = dict(paid='control', support='fixed' if d['skip'] else 'control',
                    integrated=d['chosen'], rare='joint')
        a, b = arm_cost(row, arms[left]), arm_cost(row, arms[right])
        ratios[key] = a['loss'] / b['loss']
        for k, arm in [('candidate', a), ('base', b)]:
            for field in costs[k]:
                costs[k][field] += arm[field]
    result = aggregate(ratios)
    if not result:
        return dict(passed=False)
    savings = {k: 1 - costs['candidate'][k] / total for k, total in costs['base'].items()}
    report = dict(result=result, worst_pair=max(ratios.values()), costs=costs, savings=savings)
    if cohort == 'all':
        report['groups'] = group(ratios, {k: dict(classes=r['k']) for k, r in rows.items()})
    if right == 'paid' and cohort == 'all':
        report['passed'] = (len(ratios) == 342 and result['value'] <= 1.002
                            and max(result['tasks'].values()) <= 1.02 and savings['rounds'] >= .1
                            and savings['seconds'] >= .1)
    if cohort == 'rare':
        report['passed'] = (len(ratios) == 18 and result['n'] == result['wins'] == 2
                            and result['value'] <= .99)
    return report


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    p = read('h96-policy-first-plan.json')

    def load(n, count):
        return index([r for h in p['hosts'] for r in read(f'h{n}-{h}.json')], p, count)

    controls = load(90, 1551)
    data = load(96, 1559)
    assert all(r['status'] in ('failed', 'valid') for r in data.values())
    rows = {k: r for k, r in data.items() if r['status'] == 'valid'}
    for key, row in rows.items():
        checked(row, controls[key])
    return dict(valid=len(rows), failed=sorted(set(data) - set(rows)),
                fits_in_valid_jobs=sum(len(r['fit_order']) for r in rows.values()),
                shared=sum(len(r['aliases']) for r in rows.values()),
                skipped={key: sum(r['decision'][key] for r in rows.values()) for key in ('skip', 'high', 'rare')},
                h96=compare(rows, 'support', 'paid'), h97=compare(rows, 'rare', 'paid', 'rare'),
                h98=compare(rows, 'integrated', 'paid'), high=compare(rows, 'integrated', 'paid', 'high'),
                vs_support=compare(rows, 'integrated', 'support'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
