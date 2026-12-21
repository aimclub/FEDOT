"""H70. Evaluate one fixed patience policy on saved internal curves only."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys

PINS = ["fdb05a539f8cc0cac21d90f1445275fb2dd2e2e3579726ed085394c21191b900","5441f2815ad88d3d8b4dc881adc48a7550b9f36e6ec85f1c02ea74a1c5da84b3","b6c7850f2b9af743584a5579225902e0009209dc45d2a9c413cd3b9235eb2538"]
HOSTS = ('ruthenium', 'copper', 'dysprosium')


def extract(stage):
    raw = (stage/'manifest.json').read_bytes()
    host = json.loads(raw)['host']
    assert sha256(raw).hexdigest() == PINS[HOSTS.index(host)]
    assert (stage/'QUEUE_FINISHED').exists() and not (stage/'QUEUE_FAILED').exists()
    tasks = {}
    for t in json.loads((stage/'protocol.json').read_text())['tasks']:
        if t['host'] != host:
            continue
        name = t['name']
        job = stage/'jobs'/f"{t['suite']}.{name}.fold3.sampled"
        assert (job/'COMPLETE').exists() != (job/'FAILED').exists()
        if (job/'FAILED').exists():
            tasks[name] = None
            continue
        path = job/'evidence'
        rec = json.loads((path/'combined.json').read_text())
        assert rec['seed'] == 104732 and rec['name'] == 'combined'
        curve = (path/'combined-curve.json').read_bytes()
        k = len(rec['classes'])
        metric = 'multi_logloss' if k > 2 else 'binary_logloss'
        values = json.loads(curve)['valid_0'][metric]
        tasks[name] = dict(values=values, retained=rec['rounds'], classes=k, sha256=sha256(curve).hexdigest())
    return dict(host=host, tasks=tasks)


def stop(values):
    """Zero-based best indices, strict improvements, first qualifying stop."""
    best = 0
    for i, v in enumerate(values):
        if v < values[best]:
            best = i
        elif i-best >= min(30, round(.3*best+10)):
            return i+1, best+1
    return len(values), best+1


def evaluate(record):
    values = record['values']
    assert 1 <= len(values) <= 100 and all(math.isfinite(x) and x > 0 for x in values)
    retained = record['retained']
    assert values.index(min(values))+1 == retained
    assert len(values) == min(retained+30, 100)
    paid, kept = stop(values)
    ratio = values[kept-1]/values[retained-1]
    return dict(paid=paid, kept=kept, rounds=len(values), retained=retained, ratio=ratio)


def summarize(rows, weights):
    total = sum(v['rounds'] for v in rows.values())
    paid = sum(v['paid'] for v in rows.values())
    ratios = [v['ratio'] for v in rows.values()]
    saved = 1-paid/total
    score = geometric_mean(ratios)
    return dict(n=len(rows), rounds=total, paid=paid, saved=saved,
                tree_equivalent_saved=1-sum(weights[t]*v['paid'] for t, v in rows.items()) /
                sum(weights[t]*v['rounds'] for t, v in rows.items()),
                shortened=sum(v['paid'] < v['rounds'] for v in rows.values()),
                changed=sum(v['retained'] != v['kept'] for v in rows.values()),
                ratio=score, worst=max(ratios),
                passed=len(rows) >= 32 and saved >= .05 and score <= 1.002 and max(ratios) <= 1.02)


def replay(shards, controls):
    assert [s['host'] for s in shards] == [s['host'] for s in controls] == list(HOSTS)
    rows = {'combined': {}, 'schedule': {}}
    weights, failed = {}, []
    for new, old in zip(shards, controls):
        assert set(new['tasks']) == {t for t, v in old['tasks'].items() if v}
        for t, rec in new['tasks'].items():
            if rec is None:
                failed.append(t)
                continue
            assert t not in weights and rec['classes'] >= 2
            weights[t] = 1 if rec['classes'] == 2 else rec['classes']
            rows['combined'][t] = evaluate(rec)
            rows['schedule'][t] = evaluate(old['tasks'][t]['schedule'])
    assert len(weights)+len(failed) == 38
    summary = {k: summarize(v, weights) for k, v in rows.items()}
    return dict(summary=summary, failed=failed, tasks=rows)


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    saved = [json.loads((base/f'h65-{h}.json').read_text()) for h in HOSTS]
    print(json.dumps(replay([json.loads(Path(p).read_text()) for p in sys.argv[1:]], saved),
                     allow_nan=False, indent=2))
