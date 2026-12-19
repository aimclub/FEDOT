"""H53. Exchange full input forests, keeping each classifier intact."""
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch

from structure_exchange import graph_id, matchings, populations, rebuild, runtime, tree

ROOT = Path(__file__).resolve().parent


def exchange(a, b):
    return (a[0], b[1]), (b[0], a[1])


def canonical(t):
    return t[0], tuple(sorted(map(canonical, t[1])))


def validated(gp, left, right):
    children = [rebuild(t) for t in exchange(tree(left), tree(right))]
    if not all(gp.verifier(g) and len(g.nodes) <= 4 and g.depth <= 4 for g in children):
        return []
    return [graph_id(gp, g) for g in children]


def run():
    from fedot.core.pipelines.pipeline import Pipeline
    gp = runtime()
    records = {}
    with patch.object(Pipeline, 'fit', side_effect=AssertionError('unexpected fit')) as fit:
        for name, ids, _ in populations():
            assert all(graph_id(gp, rebuild(tree(s))) == s for s in ids)
            records[name] = {f'{i}{j}': validated(gp, ids[i], ids[j]) for i, j in combinations(range(5), 2)}
        assert fit.call_count == 0
    with (ROOT/'transfers.json').open('x') as out:
        json.dump(records, out, indent=1)


def audit():
    transfers = json.loads((ROOT/'transfers.json').read_text())
    reference = json.loads((ROOT/'h52-result.json').read_text())
    native = json.loads((ROOT/'h52-cuts.json').read_text())
    assert len(reference) == len(transfers) == len(native) == 6
    rows = {}
    for name, ids, prior in populations():
        deals = transfers[name]
        assert set(deals) == set(native[name]) == {f'{i}{j}' for i, j in combinations(range(5), 2)}
        for edge, pair in deals.items():
            first, second = [tree(ids[int(i)]) for i in edge]
            # Here all donor forests are valid single-classifier pipelines.
            assert len(pair) == 2
            for child, model, donor in zip(pair, (first, second), (second, first)):
                label, forest = canonical(tree(child))
                assert label == model[0] and forest == canonical(donor)[1]
        def novel(edges):
            return sorted({g for edge in edges for g in deals[edge]} - set(prior))
        options = list(matchings())
        best = max(options, key=lambda p: len(novel(p)))
        observed = options[0]
        all_direct = {g for outcomes in native[name].values() for pair in outcomes for g in pair}
        rows[name] = dict(recorded=novel(observed), chosen=best, optimal=novel(best),
                          native=reference[name]['counts']['observed'],
                          native_ceiling=reference[name]['ceiling'],
                          exclusive=sorted(set(novel(deals))-all_direct))
    return rows


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['run']:
        run()
        with (ROOT/'result.json').open('x') as f:
            json.dump(audit(), f, indent=1)
    elif sys.argv[1:] == ['audit']:
        result = audit()
        assert json.loads(json.dumps(result)) == json.loads((ROOT/'result.json').read_text())
        print(json.dumps(result))
    else:
        raise ValueError('run or audit')
