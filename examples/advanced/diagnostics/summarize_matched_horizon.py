"""H93-H94. Match all paired control horizons before pooling across AMLB tasks."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate


def check(row, ref):
    assert row['status'] == ref['status'] == 'valid' and row['k'] >= 10
    assert all(row[k] == ref[k] for k in ('n', 'k', 'assess', 'splits'))
    c = row['cells']
    assert all(c[k] == ref['cells'][k] for k in ('control', 'control_refit', 'smooth', 'smooth_refit'))
    assert c['joint_refit']['budget'] == c['joint']['rounds']
    assert c['matched']['budget'] == c['control']['rounds'] == c['control_refit']['budget']
    assert row['shared'] == (c['joint_refit']['budget'] == c['matched']['budget'])
    if row['shared']:
        assert c['matched'] == c['joint_refit']
    for cell in c.values():
        assert 0 < cell['rounds'] <= cell['budget'] <= 100 and cell['rate'] == .1
        assert math.isfinite(cell['loss']) and cell['loss'] > 0 and 0 < cell['seconds'] <= 3240


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    p = read('h93-matched-horizon-plan.json')
    pairs, missing = {}, []
    for h in p['hosts']:
        source = {(t, f['fold']): r for f in read(f'h90-{h}.json') for t, r in f['results'].items()}
        data = read(f'h93-{h}.json')
        assert data['host'] == h and data['verified'] == 1559
        expected = {(t['name'], f) for t in p['tasks'] if t['host'] == h for f in p['folds']}
        assert len(data['results']) == len(expected)
        for row in data['results']:
            job = row['job']
            key = job['task'], job['fold']
            expected.remove(key)
            if row['status'] == 'failed':
                missing.append(key)
                continue
            check(row, source[key])
            pairs[key] = row['cells']

    def compare(a, b):
        return aggregate({k: c[a]['loss'] / c[b]['loss'] for k, c in pairs.items()})

    def passed(r):
        return (len(pairs) == 45 and r['value'] <= .99 and r['wins'] > r['losses']
                and max(r['tasks'].values()) <= 1.02)

    plain = compare('joint_refit', 'control_refit')
    smooth = compare('joint_refit', 'smooth_refit')
    matched = compare('matched', 'control_refit')
    shared = sum(c['matched']['budget'] == c['joint_refit']['budget'] for c in pairs.values())
    return dict(valid=len(pairs), missing=missing, shared=shared, fits_in_valid_jobs=3 * len(pairs) - shared,
                own_vs_plain=plain, own_vs_smooth=smooth, matched_vs_plain=matched,
                own_vs_matched=compare('joint_refit', 'matched'),
                stopped_vs_plain=compare('joint', 'control'),
                h93_passed=passed(plain) and passed(smooth), h94_passed=passed(matched))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
