"""H82 and H83. Independent donor, reuse, pooled loss and budget checks."""
import json
import math
from pathlib import Path
from statistics import median

from summarize_rate_transfer import aggregate


def key(row):
    return row['job']['task'], row['job']['part']


def horizons(controls, target):
    def group(r):
        return r['k'] == 2, r['n'] <= 5000

    donors = [r['cells']['control']['rounds'] for r in controls.values()
              if key(r)[0] != key(target)[0] and group(r) == group(target)]
    return dict(paid=target['cells']['control']['rounds'], fixed=100,
                transfer=round(median(donors)))


def check(row, ref, expected):
    assert row['job']['fold'] == 3 and row['job']['seed'] == 104732
    assert row['job']['horizons'] == expected
    assert all(row[k] == ref[k] for k in ('n', 'k', 'assess', 'splits'))
    assert row['splits']['_refit'][1] == [0, None]
    assert row['fits'] == len(set(expected.values())) - 1
    cells = row['cells']
    assert all(cells[k] == ref['cells'][k] for k in ('control', 'control_refit'))
    assert cells['control']['rounds'] == expected['paid']
    reused = {}
    for arm, cell in cells.items():
        assert 1 <= cell['rounds'] <= cell['budget'] <= 100 and cell['rate'] == .1
        assert math.isfinite(cell['loss']) and cell['loss'] > 0 and 0 < cell['seconds'] <= 3240
        if arm != 'control':
            length = expected['paid' if arm == 'control_refit' else arm]
            assert cell['budget'] == length and reused.setdefault(length, cell) == cell


def pool(rows):
    assert len(rows) == 3 and {key(r)[1] for r in rows} == {0, 1, 2}
    size = sum(r['assess'] for r in rows)
    assert all(r['n'] + r['assess'] == size and r['assess'] > 0 for r in rows)
    return {arm: sum(r['assess'] * r['cells'][arm]['loss'] for r in rows) / size
            for arm in ('control_refit', 'control', 'fixed', 'transfer')}


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    plan = read('h82-one-pass-plan.json')
    assert plan['tasks'] == read('h78-nested-refit-plan.json')['tasks']
    controls = {key(r): r for h in plan['hosts'] for r in read(f'h78-{h}.json')['results']}
    assert len(controls) == 114 and all(r['status'] == 'valid' for r in controls.values())
    tasks, failures, valid = {}, [], []
    for host in plan['hosts']:
        data = read(f'h82-{host}.json')
        assert data['host'] == host and data['verified'] == 1549
        names = {t['name'] for t in plan['tasks'] if t['host'] == host}
        assert len(data['results']) == len(names) * 3
        for task in sorted(names):
            rows = [r for r in data['results'] if key(r)[0] == task]
            assert len(rows) == 3 and {key(r)[1] for r in rows} == {0, 1, 2}
            for r in rows:
                ref = controls[key(r)]
                expected = horizons(controls, ref)
                assert expected == plan['horizons'][task][str(key(r)[1])]
                assert r['status'] in ('valid', 'failed')
                if r['status'] == 'valid':
                    check(r, ref, expected)
            if task not in data['complete']:
                failures.append(task)
                continue
            assert all(r['status'] == 'valid' for r in rows)
            tasks[task] = pool(rows)
            valid.extend(rows)

    def cost(field):
        return {arm: sum(r['cells'][arm][field] for r in valid)
                for arm in ('control', 'control_refit', 'fixed', 'transfer')}

    budgets = cost('budget')
    base = budgets['control'] + budgets['control_refit']
    count = sum(r['fits'] for r in valid)
    if len(tasks) == 38:
        # Charge the requested horizon even if the booster retains fewer trees.
        assert count == 201 and (base, budgets['fixed'], budgets['transfer']) == (17692, 11400, 8418)
    out = dict(incomplete=failures, new_fits_in_complete_tasks=count, rounds=budgets,
               retained=cost('rounds'), seconds=cost('seconds'))
    for tag, arm in [('h82', 'fixed'), ('h83', 'transfer')]:
        report = aggregate({(t, 3): a[arm] / a['control_refit'] for t, a in tasks.items()})
        savings = 1 - budgets[arm] / base if base else None
        passed = (len(tasks) == 38 and report['value'] <= plan['target']
                  and max(report['tasks'].values()) <= plan['maximum_harm']
                  and savings >= plan['minimum_savings'])
        out[tag] = dict(comparison=report, savings=savings, passed=passed)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
