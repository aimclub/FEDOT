"""H73–H75. Paired, equal-task summaries. Isolate the descriptive outer report."""
from bisect import bisect_left
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean, median
import sys


EXCLUDED = {'Shuttle', 'jungle_chess_2pcs_raw_endgame_complete', 'Covertype'}


def expected_rate(plan, row):
    n = row['n']
    limit = plan['leaves'][bisect_left(plan['thresholds'], n)]
    assert limit == row['leaves'] and sum(x[0] for x in row['split']) == n
    inputs = dict(rows=n, density=n / limit)
    rule = plan['policy']
    arm = next((a for k, lo, hi, a in rule['rules'] if lo < inputs[k] <= hi), rule['default'])
    return dict(slow=.075, combined=.1, fast=.15, high=.2)[arm]


def checked(plan, reports, outer):
    rows = {}
    seen = set()
    for report in reports:
        host, fold = report['host'], report['fold']
        assert report['verified'] == 1533 and host in plan['hosts'] and fold in plan['folds']
        assert (host, fold) not in seen
        seen.add((host, fold))
        assert report['results'].keys() == {t['name'] for t in plan['tasks'] if t['host'] == host}
        for task, row in report['results'].items():
            assert (task, fold) not in rows
            rows[task, fold] = row
            if row['status'] == 'failed':
                continue
            assert row['status'] == 'valid' and 0 < row['seconds'] <= 3600
            rate = expected_rate(plan, row)
            cells = row['cells']
            assert row['export'] == ('combined' if rate == .1 else 'frozen')
            assert ('frozen' in cells) == (rate != .1)
            assert cells['combined']['rate'] == .1 and cells[row['export']]['rate'] == rate
            assert cells.keys() <= {'combined', 'frozen', 'decay'}
            assert bool(row['outer']) == outer
            if outer:
                assert row['outer'].keys() == {'combined', row['export']}
            for name, info in cells.items():
                assert 1 <= info['retained'] <= info['paid'] <= 100
                assert info['trees'] == info['retained'] * (1 if row['classes'] == 2 else row['classes'])
                assert math.isfinite(info['loss']) and info['loss'] > 0
                if name == 'decay':
                    assert info['rate'] == .15 and info['last'] == (.05 if info['paid'] > 50 else .15)
                else:
                    assert info['rate'] == info['last']
    assert len(rows) == plan['job_count'] == 342 and len(seen) == 27
    return rows


def aggregate(pairs, difference=False):
    combine = mean if difference else geometric_mean
    center = 0 if difference else 1
    tasks = {t: combine(v for (name, _), v in pairs.items() if name == t)
             for t in sorted({k[0] for k in pairs})}
    folds = {f: combine(v for (_, fold), v in pairs.items() if fold == f)
             for f in sorted({k[1] for k in pairs})}
    if not tasks:
        return None
    wins = sum(v > 1e-8 if difference else v < 1 - 1e-8 for v in tasks.values())
    ties = sum(abs(v - center) <= 1e-8 for v in tasks.values())
    return dict(pairs=len(pairs), n=len(tasks), value=combine(tasks.values()), median=median(tasks.values()),
                wins=wins, ties=ties, losses=len(tasks) - wins - ties, tasks=tasks, folds=folds)


def capped(row):
    chosen = row['export']
    return 'combined' if row['classes'] >= 10 and row['cells'][chosen]['rate'] > .1 else chosen


def group(pairs, valid):
    return {k: aggregate({p: v for p, v in pairs.items() if (valid[p]['classes'] == 2) == binary})
            for k, binary in [('binary', True), ('multiclass', False)]}


def summarize(rows, outer=False):
    valid = {key: r for key, r in rows.items() if r['status'] == 'valid'}
    result = dict(valid=len(valid), failed=sorted(set(rows) - set(valid)))
    if outer:
        ratios, auc = {}, {}
        for key, r in valid.items():
            paired = r['amlb_export']['paired']
            assert paired.keys() == r['outer'].keys()
            left, right = paired[r['export']], paired['combined']
            ratios[key] = left['logloss'] / right['logloss']
            if r['classes'] == 2:
                auc[key] = right['competition'] - left['competition']
            else:
                assert all(a['competition'] == a['logloss'] for a in (left, right))
        return dict(**result, logloss=aggregate(ratios), groups=group(ratios, valid),
                    binary_auc_delta=aggregate(auc, difference=True))
    frozen, decay, guarded, changed = {}, {}, {}, {}
    for key, r in valid.items():
        assert not r['outer']
        c = r['cells']
        frozen[key] = c[r['export']]['loss'] / c['combined']['loss']
        guarded[key] = c[capped(r)]['loss'] / c['combined']['loss']
        if capped(r) != r['export']:
            changed[key] = guarded[key] / frozen[key]
        if 'decay' in c:
            decay[key] = c['decay']['loss'] / c['combined']['loss']
    a, b, g, delta = map(aggregate, (frozen, decay, guarded, changed))
    result['fits'] = sum(len(r['cells']) for r in valid.values())
    result['h73'] = dict(primary=a, groups=group(frozen, valid),
                         sensitivity=aggregate({k: v for k, v in frozen.items() if k[0] not in EXCLUDED}),
                         passed=len(frozen) == 342 and a['value'] <= .99)
    result['h74'] = dict(primary=b, groups=group(decay, valid),
                         switched=sum(valid[k]['cells']['decay']['paid'] > 50 for k in decay),
                         vs_frozen=aggregate({k: v / frozen[k] for k, v in decay.items()}),
                         passed=len(decay) == 342 and b['value'] <= .99 and max(b['tasks'].values()) <= 1.02)
    result['h75'] = dict(primary=g, changed=delta,
                         vs_frozen=aggregate({k: v / frozen[k] for k, v in guarded.items()}),
                         passed=len(guarded) == 342 and delta is not None and delta['n'] >= 3
                         and delta['value'] <= .99 and delta['wins'] > delta['losses']
                         and max(delta['tasks'].values()) <= 1.02 and g['value'] <= .99)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'
    plan = json.loads((root / 'h73-rate-transfer-plan.json').read_text())
    mode, *paths = sys.argv[1:]
    assert mode in ('internal', 'outer')
    reports = [report for path in paths for report in json.loads(Path(path).read_text())]
    if mode == 'outer':
        # Load the internally verified metadata only after the mode is explicit.
        for report in reports:
            path = root / f"h73-{report['host']}.json"
            original, = [r for r in json.loads(path.read_text()) if r['fold'] == report['fold']]
            assert report['results'].keys() == original['results'].keys()
            for name, row in report['results'].items():
                assert row.keys() <= {'outer', 'amlb_export'}
                report['results'][name] = dict(original['results'][name], **row)
    data = checked(plan, reports, mode == 'outer')
    print(json.dumps(summarize(data, mode == 'outer'), allow_nan=False, indent=2))
