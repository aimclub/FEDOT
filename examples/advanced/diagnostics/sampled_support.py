"""H95. Conditional pilot omission on nominal expected per-tree support."""
import json
from pathlib import Path

from summarize_full_train_transfer import index
from summarize_rate_transfer import aggregate
from summarize_support_transfer import summarize as verify


def eligible(counts):
    assert len(counts) >= 2 and min(counts) >= 1
    return 85 * min(counts) >= 100 * 1000


def passes(report, savings):
    return (report['pairs'] == 342 and report['n'] == 38 and savings['rounds'] >= .1
            and report['value'] <= 1.002 and max(report['tasks'].values()) <= 1.02)


def summarize(root):
    assert verify(root)['valid'] == 342
    plan = json.loads((root / 'h90-support-transfer-plan.json').read_text())
    rows = index([f for h in plan['hosts'] for f in json.loads((root / f'h90-{h}.json').read_text())], plan, 1551)
    pairs, switches, reverted = {}, [], []
    costs = {k: dict(rounds=0, trees=0, fit_seconds=0.) for k in ('paid', 'candidate')}
    for key, row in rows.items():
        skip = eligible(row['counts'])
        cells = row['cells']
        if skip:
            assert row['skip']
            switches.append(key)
        elif row['skip']:
            reverted.append(key)
        paid = ['control', 'control_refit']
        chosen = ['fixed' if 'fixed' in cells else 'control_refit'] if skip else paid
        if skip:
            assert cells[chosen[-1]]['budget'] == 100
        for tag, labels in [('paid', paid), ('candidate', chosen)]:
            for name in labels:
                costs[tag]['rounds'] += cells[name]['budget']
                costs[tag]['trees'] += cells[name]['budget'] * (1 if row['k'] == 2 else row['k'])
                costs[tag]['fit_seconds'] += cells[name]['fit_seconds']
        pairs[key] = cells[chosen[-1]]['loss'] / cells['control_refit']['loss']
    report = aggregate(pairs)
    savings = {k: 1 - costs['candidate'][k] / total for k, total in costs['paid'].items()}
    return dict(result=report, costs=costs, savings=savings, skipped=len(switches),
                reverted=sorted(reverted), worst_pair=max(pairs.values()), passed=passes(report, savings))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
