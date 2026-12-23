"""H107 and H108. Leave the entire target task out of the donor panel."""
from collections import defaultdict, Counter
import json
import math
from pathlib import Path
from statistics import median

from pilot_rate_choice import summarize as check
from summarize_rate_transfer import aggregate


def features(plan, row, counts):
    assert sum(counts) == row['n'] and len(counts) == row['k'] and min(counts) > 0
    leaves = plan['leaves'][sum(row['n'] > t for t in plan['thresholds'])]
    eta = row['cells'].get('adaptive', row['cells']['control'])['rate']
    return eta, [math.log2(x) for x in (row['n'] / leaves, min(counts) / leaves, row['k'])]


def profiles(panel, excluded):
    """Only outcomes from other tasks in the opposite panel may enter a profile."""
    groups = defaultdict(list)
    for task, part, signal, cells, size, k in panel:
        if task == excluded:
            continue
        rate, x = signal
        if rate != .1:
            ratio = cells['adaptive_refit']['loss'] / cells['control_refit']['loss']
            groups[task, rate].append((x, math.log(ratio)))
    return {(task, rate): ([median(col) for col in zip(*(x for x, _ in entries))],
                            median(z for _, z in entries))
            for (task, rate), entries in groups.items()}


def decide(task, signal, donors, local):
    rate, x = signal
    assert all(t != task for t, _ in donors)
    if rate == .1:
        return False, []
    rows = sorted((math.dist(x, center), t, effect)
                  for (t, eta), (center, effect) in donors.items() if rate == eta)
    if len(rows) < 3:
        return False, []
    if local:
        rows = rows[:3]
    return median(z for _, _, z in rows) < 0, [t for _, t, _ in rows]


def assess(panel, donors, local, pooled):
    scores = defaultdict(lambda: [0., 0.])
    costs = Counter()
    choices = []
    for task, part, signal, cells, size, k in panel:
        use, names = decide(task, signal, profiles(donors, task), local)
        arm = 'adaptive' if use else 'control'
        choices.append([task, part, use, names])
        pair = scores[task, 3 if pooled else part]
        for i, a in enumerate([arm, 'control']):
            first, final = cells[a], cells[a + '_refit']
            assert final['budget'] == first['rounds']
            pair[i] += final['loss'] * size
            rounds = first['budget'] + final['budget']
            name = 'chosen' if i == 0 else 'plain'
            costs[name + '_rounds'] += rounds
            costs[name + '_trees'] += rounds * (k if k > 2 else 1)
    result = aggregate({key: a / b for key, (a, b) in scores.items()})
    passed = (result['n'] == 38 and result['value'] <= .99 and result['wins'] > result['losses']
              and max(result['tasks'].values()) <= 1.02 and costs['chosen_rounds'] <= costs['plain_rounds'])
    return dict(result=result, costs=dict(costs), choices=choices, changes=sum(c[2] for c in choices), passed=passed)


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    check(root)
    plan = read('h90-support-transfer-plan.json')
    small, large = [], []
    for h in plan['hosts']:
        prefixes = read(f'h88-{h}.json')
        assert prefixes['host'] == h
        counts = {(r['job']['task'], r['job']['part']): r for r in prefixes['rows']}
        for row in read(f'h78-{h}.json')['results']:
            job = row['job']
            task, part = job['task'], job['part']
            signal = counts.pop((task, part))
            assert signal['split'] == row['splits']['']
            small.append((task, part, features(plan, row, signal['counts']), row['cells'], row['assess'], row['k']))
        assert not counts
        for fold in read(f'h90-{h}.json'):
            for task, row in fold['results'].items():
                large.append((task, fold['fold'], features(plan, row, row['counts']),
                              row['cells'], row['assess'], row['k']))
    assert len(small) == 114 and len(large) == 342
    return {name: dict(h107=assess(panel, donors, True, pooled),
                       h108=assess(panel, donors, False, pooled))
            for name, panel, donors, pooled in [('90', large, small, False), ('78', small, large, True)]}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
