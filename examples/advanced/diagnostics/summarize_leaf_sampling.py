"""H68 and H69. Join frozen H63 references to the two new fits per task."""
import json
import math
from pathlib import Path
from statistics import mean
import sys

from summarize_stack_capacity import paired


def summarize(plan, shards, controls):
    assert len(shards) == len(controls) == 3 and plan['hypothesis'] == 'H68'
    rows, failed, calibrated = {}, [], {}
    for host, shard, old in zip(plan['hosts'], shards, controls):
        assert shard['host'] == old['host'] == host and shard['verified'] > 1516
        assert old['verified'] == 1516
        tasks = {t['name'] for t in plan['tasks'] if t['host'] == host}
        assert tasks == set(shard['results']) == {t for t, r in old['results'].items() if r['status'] == 'valid'}
        for task, r in shard['results'].items():
            if r['status'] == 'failed':
                failed.append(task)
                continue
            ref = old['results'][task]
            assert r['status'] == 'valid' and all(r[k] == ref[k] for k in ('label_digest', 'metric', 'train_rows'))
            for a in ('native', 'schedule'):
                for k in ('scores', 'rounds', 'structure'):
                    assert r[k][a] == ref[k][a]
            for a, b in [('combined', 'schedule'), ('rows', 'native')]:
                assert r['structure'][a]['limit'] == r['structure'][b]['limit']
                assert 0 < r['structure'][a]['fraction'] < 1
            assert all(math.isfinite(x) for x in r['scores'].values())
            rows[task] = r
            if r['metric'] == 'logloss':
                c = r['calibration']
                assert abs(c['raw']-r['internal']['combined']) < 1e-7
                assert all(.5 <= t <= 2 for t in c['halves']+[c['full']])
                calibrated[task] = dict(metric='logloss', scores=dict(**c, original=r['scores']['combined']))
            else:
                assert r['metric'] == '1-auc' and r['calibration'] is None
    assert len(rows)+len(failed) == 38
    fractions = {a: mean(r['structure'][a]['fraction'] for r in rows.values()) for a in ['rows', 'combined']}
    mechanism = len(rows) >= 32 and all(.83 <= x <= .87 for x in fractions.values())
    contrasts, interaction = {}, {}
    for a, b in [plan['primary']]+plan['secondary']:
        contrasts[f'{a} vs {b}'] = {m: paired(rows, a, b, m) for m in ['1-auc', 'logloss']}
    for m in ['1-auc', 'logloss']:
        effects = [r['scores'] for r in rows.values() if r['metric'] == m]
        if m == '1-auc':
            interaction[m] = mean(s['schedule']-s['combined']-s['native']+s['rows'] for s in effects)
        else:
            interaction[m] = math.exp(mean(math.log(s['combined']*s['native']/(s['schedule']*s['rows']))
                                           for s in effects))
    passes = {k: mechanism and all(v['passed'] for v in group.values()) for k, group in contrasts.items()}
    internal = paired(calibrated, 'crossfit', 'raw', 'logloss')
    outer = paired(calibrated, 'outer', 'original', 'logloss')
    outer.pop('passed')
    return dict(valid=len(rows), failed=failed, fractions=fractions, mechanism=mechanism,
                primary_passed=passes['combined vs schedule'],
                both_passed=passes['combined vs schedule'] and passes['combined vs rows'],
                contrasts=contrasts, interaction=interaction,
                h69=dict(internal=internal, outer=outer, passed=internal['n'] >= 12 and internal['passed']))


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    plan = json.loads((base/'h68-leaf-sampling-plan.json').read_text())
    reports = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    controls = [json.loads((base/f'h63-{h}.json').read_text()) for h in plan['hosts']]
    print(json.dumps(summarize(plan, reports, controls), indent=2, allow_nan=False))
