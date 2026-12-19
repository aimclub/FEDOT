"""H52. Read-only enumeration of direct GOLEM exchanges on H50 parent trees."""
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
MODELS = ('lda', 'knn', 'rf', 'dt', 'logit')
OPS = MODELS + ('scaling', 'normalization', 'pca')


def tree(text):
    """Parse only this experiment's parameter-free topology. Validate full ID after restore."""
    def node(i):
        children = []
        if text[i] == '(':
            i += 1
            while True:
                child, i = node(i)
                children.append(child)
                if text[i:i+2] == ';)':
                    i += 2
                    break
                if text[i:i+2] != ';;':
                    raise ValueError(text)
                i += 2
        m = re.compile(r"/n_([a-z]+)(?:_\{[^{}]*\})?").match(text, i)
        if not m or m[1] not in OPS:
            raise ValueError(text)
        return (m[1], tuple(children)), m.end()
    result, end = node(0)
    if end != len(text):
        raise ValueError(text)
    return result


def subtrees(t):
    yield t
    for parent in t[1]:
        yield from subtrees(parent)


def shape(t):
    return tuple(sorted(shape(p) for p in t[1]))


def features(t):
    return {path for p in t[1] for path in subtrees(p)}


def proxy(a, b):
    left, right = features(a), features(b)
    distance = len(left ^ right)
    compatible = sum(shape(x) == shape(y) and x != y and bool(x[1])
                     for x in left for y in right)
    return distance, compatible


def matchings():
    for skip in reversed(range(5)):
        i, *rest = [k for k in range(5) if k != skip]
        for j in rest:
            l, m = [k for k in rest if k != j]
            yield (f'{i}{j}', f'{l}{m}')


def decisions(trees):
    weights = {f'{i}{j}': proxy(trees[i], trees[j]) for i, j in combinations(range(5), 2)}
    pairs = list(matchings())
    def score(p, k):
        return sum(weights[edge][k] for edge in p)
    return dict(observed=pairs[0], distant=max(pairs, key=lambda p: score(p, 0)),
                compatible=max(pairs, key=lambda p: score(p, 1)))


def runtime():
    from fedot.core.pipelines.pipeline_composer_requirements import PipelineComposerRequirements
    from fedot.core.pipelines.pipeline_graph_generation_params import get_pipeline_generation_params
    from fedot.core.pipelines.verification import rules_by_task
    from fedot.core.repository.tasks import Task, TaskTypesEnum
    task = Task(TaskTypesEnum.classification)
    req = PipelineComposerRequirements(primary=OPS[5:], secondary=OPS, max_depth=4,
                                       parallelization_mode='sequential', n_jobs=8)
    return get_pipeline_generation_params(req, rules_by_task(task.task_type), task)


def rebuild(t):
    from golem.core.optimisers.graph import OptGraph, OptNode
    def make(item):
        return OptNode(content={'name': item[0]}, nodes_from=[make(x) for x in item[1]])
    return OptGraph(make(t))


def graph_id(gp, graph):
    return gp.adapter.restore(graph).root_node.descriptive_id


def exchanges(gp, first, second):
    from golem.core.optimisers.genetic.operators import crossover as op
    # Ask the unmodified operator for its legal cut list. No random draws.
    all_cuts = []
    def select(options):
        all_cuts.append(len(options))
        return options[index]
    result = []
    index = 0
    while index == 0 or index < all_cuts[0]:
        with patch.object(op, 'choice', select):
            children = op.one_point_crossover(deepcopy(first), deepcopy(second), 4, gp.advisor.can_be_sink)
        if not all_cuts:
            break
        assert len(all_cuts) == index+1 and all_cuts[-1] == all_cuts[0]
        if all(gp.verifier(g) and len(g.nodes) <= 4 and g.depth <= 4
               and sum(n.content['name'] in MODELS for n in g.nodes) == 1 for g in children):
            result.append([graph_id(gp, g) for g in children])
        else:
            result.append([])
        index += 1
    return result


def populations():
    for arm in ('original', 'guard'):
        h = json.loads((ROOT/f'{arm}.json').read_text())
        for gen, step in enumerate(h['rounds'], 1):
            ids = [h['results'][u]['graph'] for u in step['paired']]
            prior = [r['graph'] for r in h['results'].values() if r['index'] < 5+4*(gen-1)]
            assert set(ids) <= set(prior) and len(set(ids)) == 5
            yield f'{arm}-{gen}', ids, prior


def run():
    from fedot.core.pipelines.pipeline import Pipeline
    gp = runtime()
    result = {}
    with patch.object(Pipeline, 'fit', side_effect=AssertionError('unexpected fit')) as fit:
        for name, ids, prior in populations():
            graphs = [rebuild(tree(s)) for s in ids]
            assert [graph_id(gp, g) for g in graphs] == ids
            result[name] = {f'{i}{j}': exchanges(gp, graphs[i], graphs[j])
                            for i, j in combinations(range(5), 2)}
        assert fit.call_count == 0
    with (ROOT/'cuts.json').open('x') as f:
        json.dump(result, f, indent=1)


def audit():
    cuts = json.loads((ROOT/'cuts.json').read_text())
    assert len(cuts) == 6
    rows = {}
    for name, ids, prior in populations():
        arms = decisions(list(map(tree, ids)))
        assert set(cuts[name]) == {f'{i}{j}' for i, j in combinations(range(5), 2)}
        def novel(pairs):
            ids_out = {s for edge in pairs for cut in cuts[name][edge] for s in cut}
            return sorted(ids_out-set(prior))
        for edge, options in cuts[name].items():
            for option in options:
                assert len(option) in (0, 2)
                for child in option:
                    t = tree(child)
                    assert t[0] in MODELS and len(list(subtrees(t))) <= 4
        rows[name] = dict(pairs=arms, counts={k: len(novel(v)) for k, v in arms.items()},
                          ceiling=max(len(novel(p)) for p in matchings()),
                          children={k: novel(v) for k, v in arms.items()})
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
