"""Join three terminal H59 read-only audits with fixed, historical fold-zero references."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

REPORTS = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
ARMS = ('A', 'B', 'C', 'D', 'D_bag', 'D_weighted')


def references(plan, public):
    assert hashlib.sha256(public.read_bytes()).hexdigest() == plan['public_sha']
    ids = {f"openml.org/t/{t['openml_task_id']}": t['name'] for t in plan['tasks']}
    found = defaultdict(list)
    with public.open(encoding='utf8', newline='') as stream:
        for r in csv.DictReader(stream):
            if (r['framework'] in ('AutoGluon_benchmark', 'lightautoml') and r['id'] in ids
                    and r['fold'] == '0' and r['constraint'] == '1h8c_gp3'):
                found[ids[r['id']], r['framework']].append(r)
    with (REPORTS/'h43-jobs.csv').open(encoding='utf8', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['side'] == 'baseline' and r['fold'] == 'fold0' and r['status'] == 'valid':
                found[r['task'], 'H43'].append(r)
    refs = defaultdict(dict)
    for (task, model), records in found.items():
        if len(records) != 1:
            continue
        r, = records
        if model == 'H43':
            metric = '1-auc' if r['metric'] == 'auc' else 'logloss'
            value = 1-float(r['score']) if metric == '1-auc' else float(r['loss'])
        else:
            metric = '1-auc' if r['type'] == 'binary' else 'logloss'
            if not r['result'] or not math.isfinite(float(r['result'])):
                continue
            value = 1-float(r['auc']) if metric == '1-auc' else float(r['logloss'])
            signed = 1-value if metric == '1-auc' else -value
            assert abs(float(r['result'])-signed) < 1e-5
        assert math.isfinite(value)
        refs[task][model] = (metric, value)
    return refs


def paired(rows, arm, base, metric):
    values = [(r['scores'][arm], r['scores'][base]) for r in rows.values()
              if r['metric'] == metric and base in r['scores']]
    win = sum(b-a > 1e-8 for a, b in values)
    lose = sum(a-b > 1e-8 for a, b in values)
    out = dict(n=len(values), wins=win, losses=lose, ties=len(values)-win-lose)
    if not values:
        return dict(**out, passed=False)
    if metric == '1-auc':
        gain = mean(b-a for a, b in values)
        return dict(**out, auc_gain=gain, passed=win > lose and gain >= .001)
    if any(a <= 0 or b <= 0 for a, b in values):
        return dict(**out, loss_ratio=None, passed=False)
    ratio = math.exp(mean(math.log(a/b) for a, b in values))
    return dict(**out, loss_ratio=ratio, passed=win > lose and ratio <= .99)


def summarize(plan, audits, refs):
    rows, failed = {}, []
    assert len(audits) == 3
    for i, audit in enumerate(audits):
        assert audit['verified'] == 1506
        assert set(audit['results']) == {t['name'] for t in plan['tasks'][i::3]}
        for task, row in audit['results'].items():
            if row['status'] == 'failed':
                failed.append(task)
                continue
            assert row['status'] == 'valid' and row['metric'] in ('1-auc', 'logloss')
            scores = {a: row['scores'][a] for a in ARMS}
            assert all(math.isfinite(x) for x in scores.values())
            for name, (metric, score) in refs.get(task, {}).items():
                assert metric == row['metric']
                scores[name] = score
            rows[task] = dict(metric=row['metric'], scores=scores)
    assert len(rows)+len(failed) == 39
    comparisons = [('D', 'C'), ('B', 'A'), ('C', 'B'), ('D_bag', 'D'), ('D_weighted', 'D')]
    comparisons.extend((a, b) for a in ARMS for b in ('H43', 'AutoGluon_benchmark', 'lightautoml'))
    stats = {f'{a} vs {b}': {m: paired(rows, a, b, m) for m in ('1-auc', 'logloss')}
             for a, b in comparisons}
    passed = len(rows) >= 32 and all(c['passed'] for c in stats['D vs C'].values())
    return dict(primary_passed=passed, failed=failed, pairs=stats, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('public', type=Path)
    parser.add_argument('audits', nargs=3, type=Path, help='Ruthenium, Copper, Dysprosium in that order')
    args = parser.parse_args()
    plan = json.loads((REPORTS/'h59-stack-capacity-plan.json').read_text())
    print(json.dumps(summarize(plan, [json.loads(p.read_text()) for p in args.audits],
                               references(plan, args.public)), allow_nan=False, indent=2))
