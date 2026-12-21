"""H65. Replay a fixed early choice from H63's internal validation curves."""
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys

ARMS = ('native', 'schedule')
PREFIX = 25
PINS = {
    'ruthenium': '94e761a225c976af6d4b3fd5eb21994cd71bde174e254160f9340cc18e6d7f4a',
    'copper': 'b1ffbd2efbd33409757a055159ab8fb9467d39b453e664daef0c3309a64e98a0',
    'dysprosium': '1df724e1f82a533b0d60eeaa0cb6b9bebaa6bcd12719b5d45ebfb4beac9f2fc9',
}


def extract(stage):
    """Read only internal fit metadata, validation logs and terminal status."""
    manifest = (stage/'manifest.json').read_bytes()
    host = json.loads(manifest)['host']
    assert hashlib.sha256(manifest).hexdigest() == PINS[host]
    assert (stage/'QUEUE_FINISHED').exists() and not (stage/'QUEUE_FAILED').exists()
    tasks = json.loads((stage/'protocol.json').read_text())['tasks']
    result = {}
    for task in tasks[list(PINS).index(host)::3]:
        name = task['name']
        run = stage/'jobs'/f"{task['suite']}.{name}.fold3.leaves"
        assert (run/'COMPLETE').exists() != (run/'FAILED').exists()
        if (run/'FAILED').exists():
            result[name] = None
            continue
        folder = run/'evidence'
        models = {}
        for arm in ARMS:
            rec = json.loads((folder/f'{arm}.json').read_text())
            assert rec['name'] == arm and rec['seed'] == 104732
            if arm == 'native':
                split = rec['split']
            assert rec['split'] == split and split[1][0] > 0
            key = 'binary_logloss' if len(rec['classes']) == 2 else 'multi_logloss'
            raw = (folder/f'{arm}-curve.json').read_bytes()
            values = json.loads(raw)['valid_0'][key]
            models[arm] = dict(values=values, retained=rec['rounds'], sha256=hashlib.sha256(raw).hexdigest())
        result[name] = models
    assert len(result) == 13
    return dict(host=host, tasks=result)


def choose(curves, steps):
    """Break exact ties in favor of the native configuration."""
    return min(ARMS, key=lambda a: min(curves[a][:steps]))


def evaluate(models):
    curves = {a: models[a]['values'] for a in ARMS}
    for a, values in curves.items():
        assert PREFIX <= len(values) <= 100 and all(math.isfinite(v) and v > 0 for v in values)
        assert 1 <= models[a]['retained'] <= len(values)
    early, full = choose(curves, PREFIX), choose(curves, None)
    best = {a: min(v) for a, v in curves.items()}
    return dict(early=early, full=full, ratio=best[early]/best[full], best=best,
                prefix={a: min(v[:PREFIX]) for a, v in curves.items()},
                paid_rounds=len(curves[early])+PREFIX, total_rounds=sum(map(len, curves.values())))


def replay(shards):
    assert [s['host'] for s in shards] == list(PINS)
    tasks, failed = {}, []
    for shard in shards:
        assert len(shard['tasks']) == 13
        for name, models in shard['tasks'].items():
            assert name not in tasks and name not in failed
            if models is None:
                failed.append(name)
            else:
                tasks[name] = evaluate(models)
    rows = list(tasks.values())
    near = sum(r['ratio'] <= 1.01 for r in rows)
    total = sum(r['total_rounds'] for r in rows)
    paid = sum(r['paid_rounds'] for r in rows)
    ratio = geometric_mean(r['ratio'] for r in rows)
    passed = len(rows) >= 32 and near >= .8*len(rows) and ratio <= 1.01 and paid <= .8*total
    return dict(passed=passed, valid=len(rows), failed=failed, within_one_percent=near,
                agreement=sum(r['early'] == r['full'] for r in rows), loss_ratio=ratio,
                paid_rounds=paid, total_rounds=total, tasks=tasks)


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        print(json.dumps(extract(Path(sys.argv[2])), allow_nan=False))
    else:
        assert sys.argv[1] == 'replay'
        print(json.dumps(replay([json.loads(Path(p).read_text()) for p in sys.argv[2:]]),
                         allow_nan=False, indent=2))
