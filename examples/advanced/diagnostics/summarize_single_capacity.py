"""Join three terminal H60 read-only audits with fixed, historical fold-one references."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from summarize_stack_capacity import paired
from single_capacity import BASE, MODELS

REPORTS = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
ARMS = MODELS + ('default', 'primary', 'refit', 'calibrated')


def references(plan, public):
    assert hashlib.sha256(public.read_bytes()).hexdigest() == plan['public_sha']
    ids = {f"openml.org/t/{t['openml_task_id']}": t['name'] for t in plan['tasks']}
    found = defaultdict(list)
    with public.open(encoding='utf8', newline='') as stream:
        for r in csv.DictReader(stream):
            if (r['framework'] in ('AutoGluon_benchmark', 'lightautoml') and r['id'] in ids
                    and r['fold'] == '1' and r['constraint'] == '1h8c_gp3'):
                found[ids[r['id']], r['framework']].append(r)
    with (REPORTS/'h43-jobs.csv').open(encoding='utf8', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['side'] == 'baseline' and r['fold'] == 'fold1' and r['status'] == 'valid':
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
        refs[task][model] = (metric, value, r.get('label_digest'))
    return refs


def summarize(plan, audits, refs):
    rows, failed, short = {}, [], []
    assert len(audits) == 3 and plan['folds'] == [1]
    for i, audit in enumerate(audits):
        assert audit['verified'] == 1510 and audit['host'] == plan['hosts'][i]
        assert set(audit['results']) == {t['name'] for t in plan['tasks'][i::3]}
        for task, row in audit['results'].items():
            if row['status'] == 'failed':
                failed.append(task)
                continue
            assert row['status'] == 'valid' and row['metric'] in ('1-auc', 'logloss')
            scores = {a: row['scores'][a] for a in ARMS}
            assert all(math.isfinite(x) for x in scores.values())
            for name, (metric, score, digest) in refs.get(task, {}).items():
                assert metric == row['metric']
                if name == 'H43':
                    assert digest == row['label_digest']
                scores[name] = score
            if not row['horizon_reached']:
                short.append(task)
            rows[task] = dict(metric=row['metric'], scores=scores, selected=row['choice']['selected'])
    assert len(rows)+len(failed) == 39
    comparisons = [('primary', 'default'), ('refit', 'primary'), ('calibrated', 'primary')]
    comparisons.extend((name+'_l2', name) for name in BASE)
    comparisons.extend((a, b) for a in ARMS for b in ('H43', 'AutoGluon_benchmark', 'lightautoml'))
    stats = {f'{a} vs {b}': {m: paired(rows, a, b, m) for m in ('1-auc', 'logloss')}
             for a, b in comparisons}
    passed = len(rows) >= 32 and all(c['passed'] for c in stats['primary vs default'].values())
    return dict(primary_passed=passed, failed=failed, refit_short=short, pairs=stats, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('public', type=Path)
    parser.add_argument('audits', nargs=3, type=Path, help='Ruthenium, Copper, Dysprosium in that order')
    args = parser.parse_args()
    plan = json.loads((REPORTS/'h60-single-capacity-plan.json').read_text())
    print(json.dumps(summarize(plan, [json.loads(p.read_text()) for p in args.audits],
                               references(plan, args.public)), allow_nan=False, indent=2))
