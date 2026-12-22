"""H78–H79. Pool the three assessment partitions before aggregating tasks."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate, expected_rate


def pool(plan, rows):
    assert len(rows) == 3 and {r['job']['part'] for r in rows} == {0, 1, 2}
    classes, = {r['k'] for r in rows}
    size = sum(r['assess'] for r in rows)
    losses, charges = {}, {}
    for r in rows:
        assert r['n'] + r['assess'] == size and r['assess'] > 0
        early, refit = r['splits'][''], r['splits']['_refit']
        assert sum(part[0] for part in early) == refit[0][0] == r['n']
        assert 0 < early[1][0] < r['n'] and refit[1] == [0, None]
        leaves = plan['leaves'][sum(r['n'] > t for t in plan['thresholds'])]
        rate = expected_rate(plan, dict(n=r['n'], leaves=leaves, split=early))
        if classes >= plan['class_cap']:
            rate = min(rate, .1)
        cells = r['cells']
        assert ('adaptive' in cells) == (rate != .1)
        for label in ('control', 'adaptive'):
            name = label if label in cells else 'control'
            stop, full = cells[name], cells[name + '_refit']
            assert stop['rate'] == full['rate'] == (.1 if label == 'control' else rate)
            assert 0 < full['rounds'] <= full['budget'] == stop['rounds'] <= stop['budget'] <= 100
            for suffix, cell in [('', stop), ('_refit', full)]:
                key = label + suffix
                assert 0 < cell['loss'] and math.isfinite(cell['loss']) and 0 < cell['seconds'] <= 3240
                losses[key] = losses.get(key, 0.) + cell['loss'] * r['assess'] / size
                charges[key] = charges.get(key, 0.) + cell['seconds']
    return dict(classes=classes, rows=size, loss=losses, seconds=charges)


def summarize(root):
    plan = json.loads((root / 'h78-nested-refit-plan.json').read_text())
    tasks, failures, count = {}, [], 0
    for host in plan['hosts']:
        data = json.loads((root / f'h78-{host}.json').read_text())
        assert data['host'] == host and data['verified'] == 1541
        names = {t['name'] for t in plan['tasks'] if t['host'] == host}
        assert len(data['results']) == 3 * len(names)
        for task in names:
            rows = [r for r in data['results'] if r['job']['task'] == task]
            assert len(rows) == 3 and all(r['job']['fold'] == 3 for r in rows)
            assert all(r['status'] in ('failed', 'valid') for r in rows)
            count += sum(len(r.get('cells', {})) for r in rows)
            if task not in data['complete']:
                failures.append(task)
                continue
            assert all(r['status'] == 'valid' for r in rows)
            tasks[task] = pool(plan, rows)

    def compare(first, second):
        ratios = {(t, 3): r['loss'][first] / r['loss'][second] for t, r in tasks.items()}
        full = aggregate(ratios)
        groups = {name: aggregate({p: v for p, v in ratios.items() if (tasks[p[0]]['classes'] == 2) == binary})
                  for name, binary in [('binary', True), ('multiclass', False)]}
        return dict(all=full, **groups)

    h78 = compare('adaptive_refit', 'adaptive')
    h79 = compare('adaptive_refit', 'control_refit')
    for report in (h78, h79):
        overall = report['all']
        report['passed'] = (len(tasks) == 38 and overall['value'] <= .99
                            and overall['wins'] > overall['losses'])
    times = {key: sum(r['seconds'][key] for r in tasks.values())
             for key in ('control', 'control_refit', 'adaptive', 'adaptive_refit')}
    return dict(fits_in_valid_jobs=count, incomplete=sorted(failures), h78=h78, h79=h79,
                baseline_refit=compare('control_refit', 'control'), stopped=compare('adaptive', 'control'),
                times=times, tasks=tasks)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
