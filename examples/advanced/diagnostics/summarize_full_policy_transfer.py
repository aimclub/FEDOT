"""Final descriptive transfer. Account for all paid, shared and newly fitted cases."""
from collections import Counter
import json
import math
from pathlib import Path

from summarize_full_train_transfer import index
from summarize_rate_transfer import aggregate, group


def checked(row, first, refit, evidence):
    n, k, minimum, horizon = evidence
    assert (n, k, horizon) == (first['n'], first['classes'], first['cells']['combined']['retained'])
    assert refit['n'] == n and refit['classes'] == k and refit['cells']['combined']['budget'] == horizon
    mode = ('joint' if k >= 10 else 'paid' if minimum < 1177 else 'shared' if horizon == 100 else 'fixed')
    assert mode == row['job']['mode']
    baseline = refit['amlb_export']
    pilot = first['cells']['combined']
    paid = refit['cells']['combined']
    if mode in ('paid', 'shared'):
        assert row['status'] == 'reuse'
        candidate = baseline['paired']['combined']
        charges = [pilot, paid] if mode == 'paid' else [paid]
    else:
        assert row['status'] == 'valid' and row['mode'] == mode and row['evidence'] == evidence
        assert 0 < row['seconds'] <= 3600 and row['classes'] == k
        exported = row['amlb_export']
        assert all(exported[key] == baseline[key] for key in ('label_sha', 'metric', 'rows'))
        assert row['export'] == 'candidate' and exported['paired'].keys() == {'candidate'}
        candidate = exported['paired']['candidate']
        cells = row['cells']
        assert ('pilot' in cells) == (mode == 'joint')
        assert cells['candidate']['budget'] == (cells['pilot']['retained'] if mode == 'joint' else 100)
        charges = list(cells.values())

    def cost(entries):
        value = 0
        for c in entries:
            budget = c['paid'] if 'paid' in c else c['budget']
            assert 0 < c['retained'] <= budget <= 100 and 0 < c['seconds'] <= 3240
            value += budget
        return dict(rounds=value, trees=value * (1 if k == 2 else k), seconds=sum(c['seconds'] for c in entries))

    base = baseline['paired']['combined']
    assert all(0 < v['logloss'] and math.isfinite(v['logloss']) for v in (candidate, base))
    return dict(mode=mode, classes=k, base=base, candidate=candidate, paid_cost=cost([pilot, paid]),
                candidate_cost=cost(charges))


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    p = read('h99-full-policy-transfer-plan.json')

    def load(n, count):
        return index([r for h in p['hosts'] for r in read(f'h{n}-{h}.json')], p, count)

    first, refit = load(73, 1533), load(84, 1550)
    valid, missing = {}, []
    for h in p['hosts']:
        data = read(f'h99-{h}.json')
        assert data['host'] == h and data['verified'] == 1561
        expected = {(t['name'], f) for t in p['tasks'] if t['host'] == h for f in p['folds']}
        for row in data['results']:
            job = row['job']
            key = t, f = job['task'], job['fold']
            expected.remove(key)
            if row['status'] == 'failed':
                missing.append(key)
                continue
            valid[key] = checked(row, first[key], refit[key], p['evidence'][t][str(f)])
        assert not expected

    def compare(modes):
        data = {k: v for k, v in valid.items() if v['mode'] in modes}
        ratios = {k: v['candidate']['logloss'] / v['base']['logloss'] for k, v in data.items()}
        auc = {k: v['base']['competition'] - v['candidate']['competition'] for k, v in data.items()
               if v['classes'] == 2}
        costs = {name: {metric: sum(v[name][metric] for v in data.values())
                        for metric in ('rounds', 'trees', 'seconds')}
                 for name in ('paid_cost', 'candidate_cost')}
        return dict(logloss=aggregate(ratios), groups=group(ratios, data),
                    binary_auc_delta=aggregate(auc, difference=True), costs=costs)

    counts = Counter(v['mode'] for v in valid.values())
    if not missing:
        assert counts == dict(joint=45, fixed=113, shared=85, paid=99)
    return dict(valid=len(valid), missing=missing, counts=counts, fits_in_valid_jobs=2*counts['joint'] + counts['fixed'],
                h99=compare({'joint'}), h100=compare(set(counts)), support=compare({'fixed', 'shared'}))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
