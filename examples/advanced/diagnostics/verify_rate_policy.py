"""H72. Deterministic lookup of real, matched TRAIN validation losses only."""
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[2]/'docs/source/benchmarks'
RATES = dict(combined=.1, slow=.075, fast=.15, high=.2)


def grid(n):
    return dict(RATES, lama=(.01, .02, .03, .04, .05)[bisect_left((10000, 20000, 100000, 300000), n)])


def choose(policy, n, leaves):
    assert set(policy) == {'default', 'rules'} and 0 < n and 2 <= leaves <= 256
    assert policy['default'] in grid(n) and len(policy['rules']) <= 5
    features = {'rows': n, 'leaves': leaves, 'density': n/leaves}
    for key, low, high, arm in policy['rules']:
        assert 0 <= low < high <= 1e9 and key in features and arm in grid(n)
        if low < features[key] <= high:
            return arm
    return policy['default']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def records(cache):
    plan = read(REPORTS/'h72-rate-plan.json')
    for host in plan['hosts']:
        meta = read(REPORTS/f'h68-{host}.json')['results']
        old = read(REPORTS/f'h70-{host}.json')['tasks']
        cells = {}
        if cache is not None:
            data = (cache/f'h72-{host}.json').read_bytes()
            assert hashlib.sha256(data).hexdigest() == read(cache/'pins.json')[host]
            shard = json.loads(data)
            assert shard['host'] == host and shard['verified'] > 1520
            cells = shard['results']
            assert cells.keys() == meta.keys()
        for name, info in meta.items():
            n = info['train_rows']
            leaves = info['structure']['combined']['limit']
            baseline = info['internal']['combined']
            assert baseline == min(old[name]['values']) > 0
            rates = grid(n)
            outcomes = {'combined': baseline}
            if name in cells:
                r = cells[name]
                assert r['status'] == 'valid' and (r['n'], r['leaves']) == (n, leaves)
                assert r['split'] == info['split'] and r['classes'] == old[name]['classes']
                assert r['cells']['combined']['loss'] == baseline
                for a, cell in r['cells'].items():
                    assert .01 <= cell['rate'] == rates[a] <= .2
                    assert 1 <= cell['retained'] <= cell['paid'] <= 100
                    assert 0 < cell['loss'] and math.isfinite(cell['loss'])
                    outcomes[a] = cell['loss']
            yield name, n, leaves, outcomes


def evaluate(policy, cache):
    chosen, ratios = {}, []
    for name, n, leaves, losses in records(cache):
        arm = choose(policy, n, leaves)
        assert name not in chosen and arm in losses
        chosen[name] = arm
        ratios.append(losses[arm]/losses['combined'])
    assert len(chosen) == 38
    return chosen, geometric_mean(ratios)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    policy = read(HERE/'rate_policy.json')
    folder = Path(sys.argv[1])
    cache = folder if (folder/'pins.json').exists() else None
    if cache is None:
        assert policy == {'default': 'combined', 'rules': []}
    choices, result = evaluate(policy, cache)
    if '--guard' in sys.argv:
        assert math.isfinite(result) and result > 0
        for n in (1, 5000, 5001, 10000, 10001, 20000, 20001, 100000, 100001, 300000, 300001):
            for limit in (16, 32, 64, 128, 244):
                assert .01 <= grid(n)[choose(policy, n, limit)] <= .2
    print(json.dumps(choices, sort_keys=True))
    print(result)
