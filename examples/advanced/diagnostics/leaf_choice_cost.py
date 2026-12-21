"""H67. Is paying for two prefixes justified against a single size rule?"""
import json
import math
from pathlib import Path
from statistics import geometric_mean

from leaf_prefix_replay import ARMS, PINS, PREFIX


def compare(models, selected):
    """Use the retained round of each model and charge every evaluated round."""
    assert selected in ARMS
    kept, cost = {}, {}
    for arm in ARMS:
        row = models[arm]
        curve = row['values']
        assert PREFIX <= len(curve) <= 100 and 1 <= row['retained'] <= len(curve)
        assert all(v > 0 and math.isfinite(v) for v in curve)
        kept[arm] = curve[row['retained']-1]
        cost[arm] = len(curve)
    assert selected == min(ARMS, key=lambda a: min(models[a]['values'][:PREFIX]))
    kept['probe'] = kept[selected]
    cost['probe'] = cost[selected] + PREFIX
    return dict(loss=kept, rounds=cost)


def summarize(rows, baseline):
    ratios = [r['loss']['probe']/r['loss'][baseline] for r in rows]
    wins = sum(r < 1-1e-8 for r in ratios)
    losses = sum(r > 1+1e-8 for r in ratios)
    ratio = geometric_mean(ratios)
    cost = sum(r['rounds']['probe'] for r in rows)
    base = sum(r['rounds'][baseline] for r in rows)
    return dict(wins=wins, losses=losses, ties=len(rows)-wins-losses,
                ratio=ratio, probe_rounds=cost, baseline_rounds=base,
                overhead=cost/base-1, more_than_two_percent_worse=sum(r > 1.02 for r in ratios))


def run(reports):
    def read(label):
        return json.loads((reports/f'h65-{label}.json').read_text(encoding='utf8'))

    frozen = read('summary')
    tasks = {}
    for host in PINS:
        shard = read(host)
        assert shard['host'] == host and len(shard['tasks']) == 13
        for task, models in shard['tasks'].items():
            assert task not in tasks
            if models is None:
                assert task == 'Dionis'
                continue
            choice = frozen['tasks'][task]
            row = compare(models, choice['early'])
            assert row['rounds']['probe'] == choice['paid_rounds']
            tasks[task] = row
    assert len(tasks) == 38 and tasks.keys() == frozen['tasks'].keys()
    contrasts = {a: summarize(tasks.values(), a) for a in ARMS}
    primary = contrasts['schedule']
    passed = primary['ratio'] <= .99 and primary['wins'] > primary['losses']
    return dict(passed=passed, valid=len(tasks), contrasts=contrasts, tasks=tasks)


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    print(json.dumps(run(base), allow_nan=False, indent=2))
