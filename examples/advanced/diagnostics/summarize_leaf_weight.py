"""Join native controls and lower-Hessian probes without selecting on outer scores."""
import json
from pathlib import Path
import sys

from summarize_stack_capacity import paired


def summarize(plan, audits):
    assert len(audits) == 3 and plan['hypothesis'] == 'H66'
    valid, failed = {}, []
    for host, shard in zip(plan['hosts'], audits):
        assert shard['host'] == host and shard['verified'] > 1500
        assert set(shard['results']) == {t['name'] for t in plan['tasks'] if t['host'] == host}
        for task, row in shard['results'].items():
            if row['status'] == 'failed':
                failed.append(task)
                continue
            assert row['status'] == 'valid' and row['matched_rounds'] >= 1
            assert row['models']['native']['threshold'] == 1
            assert row['models']['candidate']['threshold'] == .1
            valid[task] = row['models']
    assert len(valid) + len(failed) == 5
    expanded = [t for t, m in valid.items() if m['candidate']['prefix_median'] > m['native']['prefix_median']]
    degraded = [t for t, m in valid.items() if m['candidate']['internal'] > 1.02*m['native']['internal']]
    summary = {}
    for metric in ('internal', 'outer'):
        values = {t: dict(metric='logloss', scores={key: x[metric] for key, x in m.items()})
                  for t, m in valid.items()}
        summary[metric] = paired(values, 'candidate', 'native', 'logloss')
    passed = not failed and 'mfeat-factors' in expanded and not degraded and summary['internal']['passed']
    summary['outer'].pop('passed')
    return dict(passed=passed, failed=failed, expanded=expanded, degraded=degraded, **summary)


if __name__ == '__main__':
    reports = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    plan = json.loads((reports/'h66-leaf-weight-plan.json').read_text())
    print(json.dumps(summarize(plan, [json.loads(Path(p).read_text()) for p in sys.argv[1:]]),
                     indent=2, allow_nan=False))
