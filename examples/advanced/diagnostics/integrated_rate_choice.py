"""H105. Allocate existing TRAIN fits between model stability and rate selection."""
from collections import Counter
import json
from pathlib import Path

from pilot_rate_choice import choose, summarize as check_pilots
from summarize_matched_horizon import summarize as check_joint
from summarize_rate_transfer import aggregate


def route(k, minimum, pilots):
    assert k >= 2 and minimum > 0
    if k >= 10:
        return 'joint', False
    if 85 * minimum >= 100000:
        return 'fixed', False
    return choose(pilots, True)


def summarize(root):
    assert check_pilots(root)['90']['h104']['quality']
    assert check_joint(root)['valid'] == 45

    def read(name):
        return json.loads((root / name).read_text())

    p = read('h90-support-transfer-plan.json')
    costs, counts = Counter(), Counter()
    ratios, marginal = {}, {}
    decisions = []
    for h in p['hosts']:
        source = {(t, f['fold']): r for f in read(f'h90-{h}.json') for t, r in f['results'].items()}
        joint = {(r['job']['task'], r['job']['fold']): r for r in read(f'h93-{h}.json')['results']}
        for row in read(f'h103-{h}.json')['rows']:
            if row['panel'] != 90:
                continue
            key = row['task'], row['fold']
            r = source.pop(key)
            arm, extra = route(r['k'], min(r['counts']), row['pilots'])
            counts[arm] += 1
            counts['extra'] += extra
            c = r['cells']
            base = [c['control'], c['control_refit']]
            if arm == 'joint':
                j = joint.pop(key)
                assert j['splits'] == r['splits'] and j['cells']['control_refit'] == base[-1]
                chosen = [j['cells']['joint'], j['cells']['joint_refit']]
                previous = chosen
            elif arm == 'fixed':
                chosen = [c.get('fixed', c['control_refit'])]
                assert chosen[-1]['budget'] == 100
                previous = chosen
            else:
                chosen = [base[0]] + ([c['adaptive']] if extra else []) + [c[arm + '_refit']]
                previous = base
            for name, cells in [('base', base), ('previous', previous), ('choice', chosen)]:
                budget = sum(item['budget'] for item in cells)
                costs[name + '_rounds'] += budget
                costs[name + '_trees'] += budget * (r['k'] if r['k'] > 2 else 1)
            decisions.append([*key, arm, extra])
            ratios[key] = chosen[-1]['loss'] / base[-1]['loss']
            marginal[key] = chosen[-1]['loss'] / previous[-1]['loss']
        assert not source and not joint
    result = aggregate(ratios)
    passed = (len(ratios) == 342 and result['value'] <= .99 and result['wins'] > result['losses']
              and max(result['tasks'].values()) <= 1.02 and costs['choice_rounds'] < costs['base_rounds'])
    return dict(result=result, marginal=aggregate(marginal), counts=dict(counts),
                costs=dict(costs), passed=passed, decisions=decisions)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
