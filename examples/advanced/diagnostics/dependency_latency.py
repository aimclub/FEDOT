"""Source-study prototype: prediction cost of a model DAG, shared ancestors once.

No benchmark results are consumed. Timings must be measured for the intended
batch/context; this arithmetic is not a wall-clock guarantee or default policy.
"""
import math


def dependency_latency(selected,parents,costs):
    done=set();active=set()
    def visit(node):
        if node in active:raise ValueError('Dependency cycle')
        if node in done:return
        if node not in costs or node not in parents:raise ValueError('Unknown dependency cost')
        if not math.isfinite(costs[node]) or costs[node]<0:raise ValueError('Invalid prediction timing')
        active.add(node)
        for parent in parents[node]:visit(parent)
        active.remove(node);done.add(node)
    for node in selected:visit(node)
    return sum(costs[n] for n in done)


def latency_admission(ranked_best_first,parents,costs,budget):
    if not math.isfinite(budget) or budget<=0:raise ValueError('Invalid latency budget')
    kept=list(ranked_best_first)
    if len(set(kept))!=len(kept):raise ValueError('Duplicate model IDs')
    while kept and dependency_latency(kept,parents,costs)>budget:kept.pop()
    return dict(kept=kept,estimated_seconds=dependency_latency(kept,parents,costs),budget=budget)
