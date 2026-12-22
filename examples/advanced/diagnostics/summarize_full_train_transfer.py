"""Paired descriptive estimates for H84 and H85. No policy selection."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate, checked, group


def index(reports, plan, verified):
    rows = {}
    seen = set()
    for data in reports:
        host, fold = data['host'], data['fold']
        assert host in plan['hosts'] and fold in plan['folds'] and (host, fold) not in seen
        assert data['verified'] == verified
        seen.add((host, fold))
        assert data['results'].keys() == {t['name'] for t in plan['tasks'] if t['host'] == host}
        for t, r in data['results'].items():
            assert (t, fold) not in rows
            rows[t, fold] = r
    assert len(seen) == 27 and len(rows) == 342
    return rows


def pair(ref, old, full):
    assert ref['status'] == full['status'] == 'valid'
    assert ref['n'] == full['n'] == full['split'][0][0] and full['split'][1] == [0, None]
    assert ref['classes'] == full['classes'] and full['export'] == ref['export']
    assert 0 < full['seconds'] <= 3600
    before, after = old['amlb_export'], full['amlb_export']
    assert all(before[k] == after[k] for k in ('label_sha', 'metric', 'rows'))
    assert before['paired'].keys() == after['paired'].keys() == full['cells'].keys() == {'combined', ref['export']}
    cells = {}
    for rate, name in [('constant', 'combined'), ('trial48', ref['export'])]:
        pilot, refit = ref['cells'][name], full['cells'][name]
        assert pilot['rate'] == refit['rate']
        assert 1 <= refit['retained'] <= refit['budget'] == pilot['retained'] <= pilot['paid'] <= 100
        assert 0 < refit['seconds'] <= 3240 and 0 < pilot['seconds'] <= 3240
        for stage, export, seconds, budget in (
                ('stopped', before, pilot['seconds'], pilot['paid']),
                ('refit', after, pilot['seconds'] + refit['seconds'], pilot['paid'] + refit['budget'])):
            score = export['paired'][name]
            assert math.isfinite(score['logloss']) and score['logloss'] > 0
            if ref['classes'] == 2:
                assert 0 <= score['competition'] <= 1
            else:
                assert score['competition'] == score['logloss']
            cells[rate + '_' + stage] = dict(**score, seconds=seconds, rounds=budget)
    return cells


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    plan = read('h84-full-train-transfer-plan.json')
    reference = read('h73-rate-transfer-plan.json')
    assert all(reference[k] == plan[k] for k in ('policy', 'tasks', 'folds', 'seed'))

    def reports(prefix):
        return [r for h in plan['hosts'] for r in read(f'{prefix}-{h}.json')]

    meta = checked(reference, reports('h73'), False)
    old = index(reports('h73-outer'), plan, 1533)
    new = index(reports('h84'), plan, 1550)
    assert all(r['status'] in ('failed', 'valid') for r in new.values())
    rows = {k: pair(meta[k], old[k], r) for k, r in new.items() if r['status'] == 'valid'}
    count = sum(len(new[k]['cells']) for k in rows)
    if len(rows) == 342:
        assert count == plan['expected_fits'] == 603
    result = dict(valid=len(rows), failed=sorted(set(new) - set(rows)), fits_in_valid_jobs=count)
    if not rows:
        return result

    def compare(first, second):
        ratios = {k: r[first]['logloss'] / r[second]['logloss'] for k, r in rows.items()}
        auc = {k: r[second]['competition'] - r[first]['competition'] for k, r in rows.items()
               if meta[k]['classes'] == 2}
        return dict(logloss=aggregate(ratios), groups=group(ratios, meta),
                    binary_auc_delta=aggregate(auc, difference=True))

    result.update(h84_constant=compare('constant_refit', 'constant_stopped'),
                  h84_trial48=compare('trial48_refit', 'trial48_stopped'),
                  h85=compare('trial48_refit', 'constant_refit'),
                  total=compare('trial48_refit', 'constant_stopped'),
                  stopped=compare('trial48_stopped', 'constant_stopped'))
    result['interaction'] = aggregate({
        k: (r['trial48_refit']['logloss'] / r['trial48_stopped']['logloss']) /
           (r['constant_refit']['logloss'] / r['constant_stopped']['logloss']) for k, r in rows.items()})
    for field in ('seconds', 'rounds'):
        result[field] = {name: sum(r[name][field] for r in rows.values()) for name in next(iter(rows.values()))}
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
