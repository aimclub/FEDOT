"""Synthetic checks of paired contrasts, interactions and control identity."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from summarize_leaf_sampling import summarize


def fixture():
    reports = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
    plan = json.loads((reports/'h68-leaf-sampling-plan.json').read_text())
    shards, references = [], []
    for host in plan['hosts']:
        ratings = {}
        for i, t in enumerate(t for t in plan['tasks'] if t['host'] == host):
            binary = i % 2 == 0
            scores = dict(native=.4, rows=.39, schedule=.38, combined=.36)
            structure = {k: dict(limit=31 if k in ('rows', 'native') else 64,
                                 fraction=.85 if k in ('rows', 'combined') else 1.) for k in scores}
            cal = None if binary else dict(raw=.4, crossfit=.38, outer=.5, halves=[.8, .9], full=.85)
            ratings[t['name']] = dict(scores=scores, structure=structure, rounds=dict.fromkeys(scores, 60),
                                      label_digest='fixture', train_rows=11000, status='valid',
                                      metric='1-auc' if binary else 'logloss', calibration=cal,
                                      internal=dict(combined=.4))
        shards.append(dict(verified=1520, host=host, results=ratings))
        references.append(dict(verified=1516, host=host, results=deepcopy(ratings)))
    return plan, shards, references


def test_primary_and_descriptive():
    plan, shards, refs = fixture()
    result = summarize(plan, shards, refs)
    assert result['primary_passed'] and result['both_passed']
    assert result['interaction']['1-auc'] == pytest.approx(.01)
    assert result['interaction']['logloss'] == pytest.approx(.36*.4/(.38*.39))
    assert result['h69']['passed'] and result['h69']['outer']['losses'] == 18
    assert 'passed' not in result['h69']['outer']
    for shard in shards:
        for r in shard['results'].values():
            r['scores']['rows'] = .35
    result = summarize(plan, shards, refs)
    assert result['primary_passed'] and not result['both_passed']


def test_reject_broken_controls():
    plan, shards, refs = fixture()
    first = next(iter(shards[0]['results'].values()))
    first['structure']['combined']['fraction'] = 1.
    with pytest.raises(AssertionError):
        summarize(plan, shards, refs)
    first['structure']['combined']['fraction'] = .85
    first['scores']['native'] += .001
    with pytest.raises(AssertionError):
        summarize(plan, shards, refs)
