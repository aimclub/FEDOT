"""Recheck all H72 rule scores, retained policies, guards and group sensitivities."""
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median


def load_evidence(root):
    def read(name):
        return json.loads((root / name).read_text(encoding='utf-8'))

    plan = read('h72-rate-plan.json')
    dataset = {}
    for host in plan['hosts']:
        shard = read(f'h72-{host}.json')
        controls = read(f'h68-{host}.json')['results']
        assert shard['host'] == host and shard['verified'] == 1524
        expected = {t['name'] for t in plan['tasks'] if t['host'] == host}
        assert shard['results'].keys() == expected == controls.keys()
        assert not dataset.keys() & expected
        for name, row in shard['results'].items():
            ref = controls[name]
            assert row['status'] == 'valid' and 0 < row['seconds'] <= 3600
            assert row['split'] == ref['split'] and row['n'] == ref['train_rows']
            assert row['leaves'] == ref['structure']['combined']['limit']
            assert row['cells']['combined']['loss'] == ref['internal']['combined']
            level = sum(row['n'] > t for t in (10000, 20000, 100000, 300000))
            rates = dict(lama=(level + 1) / 100, slow=.075, combined=.1, fast=.15, high=.2)
            assert row['cells'].keys() == rates.keys()
            for key, cell in row['cells'].items():
                assert cell['rate'] == rates[key] and 0 < cell['seconds'] <= plan['max_pipeline']
                assert 1 <= cell['retained'] <= cell['paid'] <= plan['cap'] == 100
                assert isfinite(cell['loss']) and cell['loss'] > 0
                if name == 'mfeat-factors':
                    assert abs(cell['loss'] - cell['replay_loss']) < 1e-12
            dataset[name] = row
    return dataset


def allocation(rule, r):
    values = dict(rows=r['n'], leaves=r['leaves'], density=r['n']/r['leaves'])
    for field, lower, upper, choice in rule['rules']:
        if lower < values[field] <= upper:
            return choice
    return rule['default']


def summarize(dataset, trials):
    assert len(trials) == 50 and len(dataset) == 38
    arms = next(iter(dataset.values()))['cells'].keys()
    baseline = {k: v['cells']['combined']['loss'] for k, v in dataset.items()}
    ratios = [{name: 1. for name in dataset}]
    vectors = {tuple('combined' for _ in dataset)}
    best, retained, first, gains = 1., 0, None, []
    for i, t in enumerate(trials, 1):
        assert t['iteration'] == t['seq'] == i and t['run_id'] == trials[0]['run_id']
        assert abs(t['previous_metric'] - best) < 1e-12
        assert len(t['rule']['rules']) <= 5 and t['rule']['default'] in arms
        for field, low, high, arm in t['rule']['rules']:
            assert field in ('rows', 'leaves', 'density') and 0 <= low < high <= 1e9
            assert arm in arms
        assignments = {name: allocation(t['rule'], row) for name, row in dataset.items()}
        assert assignments == t['assignments']
        vector = tuple(assignments.values())
        assert vector not in vectors
        vectors.add(vector)
        per_task = {n: dataset[n]['cells'][choice]['loss']/baseline[n] for n, choice in assignments.items()}
        ratios.append(per_task)
        score = geometric_mean(per_task.values())
        assert abs(score-t['trial_metric']) < 1e-12
        if score < best:
            assert t['guard'] == 'pass' and t['outcome'] == 'keep'
            assert t['head'] == t['trial_commit'] and t['revert_commit'] is None
            best, retained = score, i
            gains.append(i)
            if first is None and best <= .99:
                first = i
        else:
            assert t['outcome'] == 'discard' and t['guard'] == 'not_run'
            assert t['revert_commit'] and t['head'] == t['revert_commit'] != t['trial_commit']
        assert abs(t['retained_metric']-best) < 1e-12
    chosen = ratios[retained]
    omitted, transferred = {}, {}
    for task in dataset:
        scores = [geometric_mean(x for k, x in v.items() if k != task) for v in ratios]
        omitted[task] = scores[retained]
        rule_id = scores.index(min(scores))
        transferred[task] = dict(iteration=rule_id, ratio=ratios[rule_id][task])
    groups = {}
    for tag in ('binary', 'multiclass', '16', '32', '64', '128', '244'):
        values = [chosen[n] for n, r in dataset.items()
                  if tag in (str(r['leaves']), 'binary' if r['classes'] == 2 else 'multiclass')]
        groups[tag] = dict(n=len(values), ratio=geometric_mean(values), median=median(values))
    return dict(iterations=50, distinct=len(vectors)-1, improvements=gains,
                best_iteration=retained, first_target=first, ratio=best, median=median(chosen.values()),
                wins=sum(v < 1-1e-8 for v in chosen.values()), losses=sum(v > 1+1e-8 for v in chosen.values()),
                groups=groups, omit_range=[min(omitted.values()), max(omitted.values())],
                leave_one_out_fixed_menu=geometric_mean(r['ratio'] for r in transferred.values()),
                fixed_menu_choices=transferred, per_task=chosen)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required for audit')
    root = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    history = json.loads((root / 'h72-history.json').read_text(encoding='utf-8'))
    report = summarize(load_evidence(root), history)
    assert history[report['best_iteration'] - 1]['rule'] == json.loads((root / 'h72-best.json').read_text())
    print(json.dumps(report, indent=2, allow_nan=False))
