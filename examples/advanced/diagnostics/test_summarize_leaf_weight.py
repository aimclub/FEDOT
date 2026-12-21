import json
from pathlib import Path

from summarize_leaf_weight import summarize


def test_internal_guard_independent_of_outer_metric():
    plan = json.loads((Path(__file__).resolve().parents[3]/
                       'docs/source/benchmarks/h66-leaf-weight-plan.json').read_text())
    shards = []
    for host in plan['hosts']:
        records = {}
        for task in plan['tasks']:
            if task['host'] == host:
                models = dict(native=dict(threshold=1, prefix_median=2, internal=.5, outer=.3),
                              candidate=dict(threshold=.1, prefix_median=5, internal=.4, outer=.6))
                records[task['name']] = dict(status='valid', matched_rounds=4, models=models)
        shards.append(dict(host=host, results=records, verified=1519))
    assert summarize(plan, shards)['passed']
    records['car']['models']['candidate']['internal'] = .52
    assert not summarize(plan, shards)['passed']
