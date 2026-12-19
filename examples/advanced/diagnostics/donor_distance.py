"""H58. Matched recipient contrasts across the full donor set, before mutation."""
import json
import math
from pathlib import Path
import sys

from frontend_fit import audit as verify_archive, recheck, save
from structure_exchange import populations, proxy, tree

ROOT = Path(__file__).resolve().parent


def choices(ids, deals, prior, i):
    head = tree(ids[i])
    out = {}
    for j, partner in enumerate(ids):
        if i == j:
            continue
        edge = ''.join(map(str, sorted((i, j))))
        child = deals[edge][int(i > j)]
        donor = tree(partner)
        name, branches = tree(child)
        assert name == head[0] and sorted(branches) == sorted(donor[1])
        if child not in prior:
            out[child] = proxy(head, donor)[0]
    return out


def contrast(options, known):
    if len(set(options.values())) < 2:
        return 'no_range'
    if not set(options) <= known:
        return 'incomplete'
    def at(value):
        return tuple(sorted(k for k, v in options.items() if v == value))
    return at(min(options.values())), at(max(options.values()))


def summarize(rows):
    ratios = [r['far_loss']/r['near_loss'] for r in rows]
    ratio = math.exp(sum(map(math.log, ratios))/len(ratios)) if ratios else None
    wins = sum(r < 1-1e-10 for r in ratios)
    losses = sum(r > 1+1e-10 for r in ratios)
    return dict(count=len(rows), ratio=ratio, wins=wins, losses=losses,
                passed=len(rows) >= 2 and ratio <= .99 and wins > losses)


def archive():
    checked = verify_archive()
    saved = json.loads((ROOT/'h54-result.json').read_text())
    assert 0 < saved.pop('seconds') <= 240 and saved == checked
    losses, discrepancies = {}, []
    for arm in ('original', 'guard'):
        h = json.loads((ROOT/f'{arm}.json').read_text())
        assert len(h['results']) == 17 and len(h['fits']) == 51
        for i, record in enumerate(h['results'].values()):
            key, fit = record['graph'], record['fitness']
            assert record['index'] == i
            if arm == 'guard':
                recheck(ROOT/'guard', ROOT/'train.csv', i, key, fit)
            first = losses.setdefault(key, fit[0])
            if abs(first-fit[0]) > 1e-10:
                discrepancies.append(dict(key=key, original=first, guard=fit[0]))
    for row in checked['fresh']:
        assert row['key'] not in losses
        losses[row['key']] = row['loss']
    return losses, discrepancies


def audit():
    transfers = json.loads((ROOT/'h53-transfers.json').read_text())
    losses, discrepancies = archive()
    seen, pairs, census = set(), [], []
    for name, ids, prior in populations():
        for i, recipient in enumerate(ids):
            options = choices(ids, transfers[name], prior, i)
            result = contrast(options, losses.keys())
            item = dict(snapshot=name, recipient=recipient, options=options)
            census.append(item)
            if isinstance(result, str):
                item['status'] = result
                continue
            near, far = result
            identity = recipient, near, far
            if identity in seen:
                item['status'] = 'duplicate'
                continue
            seen.add(identity)
            item['status'] = 'included'
            pairs.append(dict(snapshot=name, recipient=recipient, near=list(near), far=list(far),
                              near_loss=sum(losses[k] for k in near)/len(near),
                              far_loss=sum(losses[k] for k in far)/len(far)))
    assert len(census) == 30
    return dict(census=census, pairs=pairs, discrepancies=discrepancies, **summarize(pairs))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['run']:
        save(ROOT/'result.json', audit())
    elif sys.argv[1:] == ['audit']:
        result = audit()
        assert result == json.loads((ROOT/'result.json').read_text())
        print(json.dumps(result))
    else:
        raise ValueError('run or audit')
