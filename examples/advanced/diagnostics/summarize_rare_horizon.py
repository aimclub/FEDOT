"""Aggregate H101 and H102, using only the two registered TRAIN panels."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate


def check(row, ref):
    assert row['status'] == ref['status'] == 'valid' and row['k'] == 2
    assert min(ref['counts']) * 20 < ref['n']
    assert all(row[k] == ref[k] for k in ('n', 'k', 'assess', 'splits'))
    c = row['cells']
    assert all(c[k] == ref['cells'][k] for k in ('control', 'control_refit'))
    assert c['joint_refit']['budget'] == c['joint']['rounds']
    assert c['matched']['budget'] == c['control']['rounds'] == c['control_refit']['budget']
    assert row['shared'] == (c['joint_refit']['budget'] == c['matched']['budget'])
    if row['shared']:
        assert c['matched'] == c['joint_refit'] and row['detail']['matched'] == row['detail']['joint_refit']
    for cell in c.values():
        assert 0 < cell['rounds'] <= cell['budget'] <= 100 and cell['rate'] == .1
        assert math.isfinite(cell['loss']) and cell['loss'] > 0 and 0 < cell['seconds'] <= 3240
    for key in ('control_refit', 'joint_refit', 'matched'):
        metrics = row['detail'][key]
        assert all(0 <= metrics[m] <= 1 for m in ('auc', 'ap'))
        assert metrics['rare_count'] == row['detail']['control_refit']['rare_count']
        share = metrics['rare_count'] / row['assess']
        assert 0 < share < 1
        loss = share * metrics['rare_loss'] + (1 - share) * metrics['common_loss']
        assert abs(loss - c[key]['loss']) < 1e-12


def passed(result):
    return bool(result and result['pairs'] == 18 and result['wins'] == result['n'] == 2
                and result['value'] <= .99)


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    p = read('h101-rare-horizon-plan.json')
    data = read('h101-ruthenium.json')
    assert data['host'] == 'ruthenium' and data['verified'] == 1566
    source = {(t, f['fold']): r for f in read('h90-ruthenium.json') for t, r in f['results'].items()}
    keys = {(t['name'], f) for t in p['tasks'] for f in p['folds']}
    assert len(data['results']) == len(keys) == 18
    pairs, missing = {}, []
    for row in data['results']:
        key = row['job']['task'], row['job']['fold']
        keys.remove(key)
        if row['status'] == 'failed':
            missing.append(key)
            continue
        check(row, source[key])
        pairs[key] = row

    def compare(a, b):
        return aggregate({k: r['cells'][a]['loss'] / r['cells'][b]['loss'] for k, r in pairs.items()})

    def extra(arm, metric):
        diff = metric in ('auc', 'ap')
        values = {}
        for k, r in pairs.items():
            a, b = (r['detail'][v][metric] for v in (arm, 'control_refit'))
            values[k] = a - b if diff else a / b
        return aggregate(values, difference=diff)

    plain = compare('joint_refit', 'control_refit')
    matched = compare('matched', 'control_refit')
    shared = sum(r['shared'] for r in pairs.values())
    detail = {a: {m: extra(a, m) for m in ('rare_loss', 'common_loss', 'auc', 'ap')}
              for a in ('joint_refit', 'matched')}
    rounds = {a: sum(r['cells'][a]['budget'] for r in pairs.values())
              for a in ('joint', 'joint_refit', 'matched', 'control', 'control_refit')}
    return dict(valid=len(pairs), missing=missing, shared=shared, fits_in_valid_jobs=3 * len(pairs) - shared,
                own_vs_plain=plain, matched_vs_plain=matched, own_vs_matched=compare('joint_refit', 'matched'),
                detail=detail, requested_rounds=rounds, h101_passed=passed(plain), h102_passed=passed(matched))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
