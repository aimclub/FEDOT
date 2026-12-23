"""Count executed AMLB jobs and distinct training calls from H73 through H111."""
from collections import Counter
import json
from pathlib import Path


EXPECTED = {73: 342, 76: 40, 78: 114, 80: 48, 82: 114, 84: 342, 86: 15,
            90: 342, 93: 45, 96: 342, 99: 158, 101: 18, 109: 18, 110: 18}


def calls(stage, row):
    if row['status'] == 'reuse':
        assert stage == 99 and 'cells' not in row and row['job']['mode'] in ('paid', 'shared')
        return 0
    assert row['status'] == 'valid' and 0 < row['seconds'] <= 3600
    cells = row['cells']
    if stage == 76:
        assert cells.keys() == {'bounded', 'smooth', 'combined'}
        return 2
    if stage == 80:
        assert len(cells) == 6 and 'baseline_refit' in cells
        return 4
    if stage == 82:
        assert row['fits'] in (1, 2)
        return row['fits']
    if stage == 86:
        return len([k for k in cells if k.startswith(('joint', 'uncapped'))])
    if stage in (93, 101):
        assert row['shared'] == (cells['matched']['budget'] == cells['joint_refit']['budget'])
        return 3 - int(row['shared'])
    if stage == 96:
        assert len(cells) - len(row['aliases']) == len(row['fit_order'])
        return len(row['fit_order'])
    return len(cells)


def summarize(root):
    totals, stages = Counter(), {}
    for stage, count in EXPECTED.items():
        hosts = ['ruthenium'] if stage >= 101 else ['ruthenium', 'copper', 'dysprosium']
        result, seen = Counter(), set()
        for host in hosts:
            raw = json.loads((root / f'h{stage}-{host}.json').read_text())
            for batch in raw if isinstance(raw, list) else [raw]:
                assert batch['host'] == host
                items = batch['results']
                if isinstance(items, dict):
                    rows = [((task, batch['fold'], 0), row) for task, row in items.items()]
                else:
                    rows = [((r['job']['task'], r['job']['fold'], r['job'].get('part', 0)), r) for r in items]
                for key, row in rows:
                    assert key not in seen
                    seen.add(key)
                    n = calls(stage, row)
                    assert n > 0 or row['status'] == 'reuse'
                    if n:
                        result['jobs'] += 1
                        result['fits'] += n
                        result['amlb_seconds'] += row['seconds']
                    else:
                        result['reused_jobs'] += 1
        assert result['jobs'] == count and result['reused_jobs'] == (184 if stage == 99 else 0)
        totals.update(result)
        stages[str(stage)] = dict(result, amlb_seconds=round(result['amlb_seconds'], 2))
    return dict(stages=stages, totals=dict(totals, amlb_seconds=round(totals['amlb_seconds'], 2)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
