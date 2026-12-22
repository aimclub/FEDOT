"""Verify the published H72 measurements and decisions without running a model."""
import json
from pathlib import Path

import pytest

from audit_rate_policies import allocation, load_evidence, summarize


ROOT = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'


def read(name):
    return json.loads((ROOT / f'h72-{name}.json').read_text(encoding='utf-8'))


def test_published_run():
    history = read('history')
    report = summarize(load_evidence(ROOT), history)
    assert report == read('summary')
    assert report['distinct'] == 50 and report['first_target'] == 11
    assert report['best_iteration'] == 48 and history[47]['rule'] == read('best')
    assert len(report['improvements']) == 11 and report['ratio'] <= .99


def test_density_precedes_size():
    rule = read('best')
    assert allocation(rule, dict(n=40960, leaves=32)) == 'high'
    assert allocation(rule, dict(n=40961, leaves=32)) == 'slow'
    assert allocation(rule, dict(n=49152, leaves=32)) == 'slow'
    assert allocation(rule, dict(n=49153, leaves=32)) == 'high'


@pytest.mark.parametrize('bad', ['duplicate', 'short', 'guard', 'loss', 'revert'])
def test_reject_inconsistent_export(bad):
    rows = load_evidence(ROOT)
    history = read('history')
    if bad == 'duplicate':
        for key in ('rule', 'assignments', 'trial_metric'):
            history[1][key] = history[0][key]
    elif bad == 'short':
        history.pop()
    elif bad == 'guard':
        history[47]['guard'] = 'fail'
    elif bad == 'loss':
        rows['Shuttle']['cells']['fast']['loss'] *= 1.01
    elif bad == 'revert':
        history[0]['revert_commit'] = None
    with pytest.raises(AssertionError):
        summarize(rows, history)
