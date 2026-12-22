"""Paired TRAIN replication for support, capped rates and smoothing."""
import json
import math
from pathlib import Path

from summarize_full_train_transfer import index
from summarize_rate_transfer import aggregate, expected_rate, group


def checked(plan, row, ref):
    assert row['status'] == 'valid' and 0 < row['seconds'] <= 3600
    assert row['k'] == ref['classes'] == len(row['counts'])
    assert row['n'] == sum(row['counts']) and min(row['counts']) > 0
    assert row['n'] + row['assess'] == ref['n'] and row['assess'] == math.ceil(ref['n'] / 5)
    assert row['splits']['_refit'][0][0] == row['n'] and row['splits']['_refit'][1] == [0, None]
    assert row['skip'] == (min(row['counts']) >= 1000)
    leaves = plan['leaves'][sum(row['n'] > t for t in plan['thresholds'])]
    rate = expected_rate(plan, dict(n=row['n'], leaves=leaves, split=row['splits']['']))
    if row['k'] >= 10:
        rate = min(rate, .1)
    rates = dict(control=.1)
    if rate != .1:
        rates['adaptive'] = rate
    if row['k'] >= 10:
        rates['smooth'] = .1
    cells = row['cells']
    keys = set(rates) | {k + '_refit' for k in rates}
    for arm, eta in rates.items():
        first, full = cells[arm], cells[arm + '_refit']
        assert first['rate'] == full['rate'] == eta
        assert full['budget'] == first['rounds']
    if row['skip'] and cells['control']['rounds'] != 100:
        keys.add('fixed')
        assert cells['fixed']['rate'] == .1 and cells['fixed']['budget'] == 100
    assert keys == cells.keys()
    for c in cells.values():
        assert 0 < c['rounds'] <= c['budget'] <= 100 and math.isfinite(c['loss']) and c['loss'] > 0
        assert 0 < c['fit_seconds'] <= c['seconds'] <= 3240


def charge(row, skip):
    cells = row['cells']
    names = ['control', 'control_refit']
    if skip and row['skip']:
        names = ['fixed' if 'fixed' in cells else 'control_refit']
        assert cells[names[0]]['budget'] == 100
    rounds = sum(cells[k]['budget'] for k in names)
    return dict(rounds=rounds, trees=rounds * (1 if row['k'] == 2 else row['k']),
                fit_seconds=sum(cells[k]['fit_seconds'] for k in names),
                loss=cells[names[-1]]['loss'])


def report(rows, tag):
    costs = {name: dict(rounds=0, trees=0, fit_seconds=0.) for name in ('paid', 'shortcut')}
    pairs = {}
    for key, row in rows.items():
        c = row['cells']
        if tag == 'h92' and row['k'] < 10:
            continue
        if tag == 'h90':
            for policy in costs:
                values = charge(row, policy == 'shortcut')
                for field in costs[policy]:
                    costs[policy][field] += values[field]
            pairs[key] = values['loss'] / c['control_refit']['loss']
        elif tag == 'h91':
            pairs[key] = c.get('adaptive_refit', c['control_refit'])['loss'] / c['control_refit']['loss']
        elif tag == 'h92':
            pairs[key] = c['smooth_refit']['loss'] / c['control_refit']['loss']
        else:
            assert tag == 'refit'
            pairs[key] = c['control_refit']['loss'] / c['control']['loss']
    result = aggregate(pairs)
    groups = group(pairs, {k: dict(classes=r['k']) for k, r in rows.items()})
    out = dict(result=result, groups=groups)
    complete = len(pairs) == (45 if tag == 'h92' else 342)
    if tag == 'h90':
        savings = {k: 1 - costs['shortcut'][k] / total if total else None for k, total in costs['paid'].items()}
        out.update(costs=costs, savings=savings, skipped=sum(r['skip'] for r in rows.values()))
        passed = complete and savings['rounds'] >= .1 and result['value'] <= 1.002
    elif tag in ('h91', 'h92'):
        passed = complete and result['value'] <= .99 and result['wins'] > result['losses']
    else:
        return out
    out['passed'] = passed and max(result['tasks'].values()) <= 1.02
    return out


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    plan = read('h90-support-transfer-plan.json')

    def load(n, count):
        return index([r for h in plan['hosts'] for r in read(f'h{n}-{h}.json')], plan, count)

    controls = load(73, 1533)
    data = load(90, 1551)
    assert all(r['status'] in ('valid', 'failed') for r in data.values())
    valid = {k: r for k, r in data.items() if r['status'] == 'valid'}
    for key, row in valid.items():
        checked(plan, row, controls[key])
    out = dict(valid=len(valid), failed=sorted(set(data) - set(valid)),
               fits_in_valid_jobs=sum(len(r['cells']) for r in valid.values()))
    for tag in ('h90', 'h91', 'h92', 'refit'):
        out[tag] = report(valid, tag)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
