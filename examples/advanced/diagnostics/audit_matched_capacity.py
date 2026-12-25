"""Decompose H122 pilot validation loss at matched rounds and at the native clock."""
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curve(record, reference):
    metric = 'multi_logloss'
    history = list(record['curve']['valid_0'][metric])
    n = record['rounds']
    assert record['evaluated'] == n == reference['it'] == reference['evaluated']
    assert reference['stopped'] and record['best'] == n == len(history)+1 and 2 <= n <= 100
    assert record['params']['num_leaves'] == reference['leaves']
    assert record['seconds'] == reference['seconds']
    assert record['loss'] == record['scores']['valid_0'][metric]
    history.append(record['loss'])
    assert all(math.isfinite(x) and x > 0 for x in history)
    return history


def compare(control, support):
    n = min(len(control), len(support))
    matched = support[n-1] / control[n-1]
    total = support[-1] / control[-1]
    extra = (support[-1] / support[n-1]) / (control[-1] / control[n-1])
    assert math.isclose(total, matched * extra, rel_tol=1e-12)
    return dict(control=len(control), support=len(support), common=n, matched=matched,
                total=total, extra=extra, at_common=[control[n-1], support[n-1]],
                at_end=[control[-1], support[-1]])


def audit(stage, previous):
    assert digest(previous) == '586113f0f9d2f62fa74c0c1e52f6fd2e3da27263a24e9f7058b981ccf71463c3'
    source = json.loads(previous.read_text())
    assert digest(stage/'manifest.json') == source['manifest'] == '0769492aa3cd8e6c510c37b84df8d8d207b5fa42e64ccd7ed4525fc01ee79ce0'
    files = json.loads((stage/'manifest.json').read_text())['files']
    assert len(files) == 1543 and (stage/'QUEUE_FINISHED').exists()
    assert all(digest(stage/k) == v for k, v in files.items())
    records = []
    for r in source['records']:
        f = r['job']['fold']
        assert r['status'] == 'valid' and r['k'] == 355
        folder = stage/'jobs'/f'large.Dionis.fold{f}.capacity'/'evidence'
        curves, hashes = [], []
        split = None
        for arm, leaves in [('control', 128), ('support', 28)]:
            file = folder/(arm+'.json')
            hashes.append(digest(file))
            rec = json.loads(file.read_text())
            if split is None:
                split = rec['split']
            assert rec['split'] == split and rec['params'] == dict(
                fit_time_limit=81., num_leaves=leaves, bagging_freq=1, bagging_fraction=.85,
                use_eval_set=True, n_estimators=100, learning_rate=.1)
            curves.append(curve(rec, r['cells'][arm]))
        records.append(dict(fold=f, input_sha=hashes, first=r['order'][0], **compare(*curves)))
    assert [r['fold'] for r in records] == list(range(10))
    groups = {}
    for first in ['all', 'control', 'support']:
        rows = [r for r in records if first == 'all' or first == r['first']]
        assert len(rows) == (10 if first == 'all' else 5)
        groups[first] = {key: geometric_mean(r[key] for r in rows) for key in ['matched', 'extra', 'total']}
    wins = sum(r['matched'] < 1 for r in records)
    passed = wins > 5 and groups['all']['matched'] <= .99 and all(v['matched'] <= 1 for v in groups.values())
    return dict(host='ruthenium', records=records, groups=groups, wins=wins, passed=passed, fits=0)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    source, report, dest = map(Path, sys.argv[1:])
    result = audit(source, report)
    with dest.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(digest(dest), len(result['records']))
