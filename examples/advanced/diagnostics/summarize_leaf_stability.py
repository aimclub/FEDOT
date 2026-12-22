"""Verify paired H76/H77 comparisons against H73 TRAIN controls."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate


def compare(rows, name):
    pairs, changed = {}, set()
    for (task, fold), row in rows.items():
        if row['status'] != 'valid' or name not in row['cells']:
            continue
        ctrl, alt = row['cells']['combined'], row['cells'][name]
        assert 0 < alt['retained'] <= alt['paid'] <= 100 and alt['trees'] == row['classes'] * alt['retained']
        assert math.isfinite(alt['loss']) and alt['loss'] > 0
        pairs[task, fold] = alt['loss'] / ctrl['loss']
        if name == 'bounded':
            assert alt['maximum'] <= .100000001 and alt['over'] == 0
            if alt['at'] > 0:
                changed.add(task)
        elif alt['leaf_sha256'] != ctrl['leaf_sha256']:
            changed.add(task)
    stats = aggregate(pairs)
    passed = (len(pairs) == 40 and len(changed) == 5 and stats['value'] <= .99
              and stats['wins'] >= 3 and max(stats['tasks'].values()) <= 1.02)
    return dict(passed=passed, affected=sorted(changed), summary=stats)


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text(encoding='utf8'))

    plan = read('h76-leaf-stability-plan.json')
    rows = {}
    for host in plan['hosts']:
        previous = {r['fold']: r['results'] for r in read(f'h73-{host}.json')}
        shard = read(f'h76-{host}.json')
        assert shard['verified'] == 1541 and shard['host'] == host
        tasks = [t['name'] for t in plan['tasks'] if t['host'] == host]
        for r in shard['results']:
            task, fold = r['job']['task'], r['job']['fold']
            assert task in tasks and fold in plan['folds'] and (task, fold) not in rows
            rows[task, fold] = r
            if r['status'] == 'failed':
                continue
            assert r['status'] == 'valid' and r['classes'] >= 10 and 0 < r['seconds'] <= 3600
            ref = previous[fold][task]
            assert all(ref[k] == r[k] for k in ('n', 'split', 'classes'))
            for key, value in ref['cells']['combined'].items():
                if key not in ('best', 'rate', 'last'):
                    assert r['cells']['combined'][key] == value
    assert len(rows) == plan['job_count'] == 40
    return dict(h76=compare(rows, 'bounded'), h77=compare(rows, 'smooth'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
