import numpy as np
import pytest

from pilot_temperature import tally, verify
from summarize_pilot_temperature import summarize


def test_error_contributions():
    raw = np.tile([.7, .2, .1], (20, 1))
    adjusted = np.tile([.8, .15, .05], (20, 1))
    y = np.arange(20) % 3
    r = tally(raw, adjusted, y)
    assert r['wrong_delta'] > 0 > r['right_delta']
    assert abs(r['wrong_delta']+r['right_delta']-r['scaled']+r['raw']) < 1e-12
    with pytest.raises(AssertionError):
        tally(raw, adjusted[:, ::-1], y)
    with pytest.raises(AssertionError):
        verify([{'assessments': dict(initial=r, refit=r)}],
               [{'assessments': dict(initial=dict(r, scaled=0.), refit=r)}])


def test_interaction():
    plan = dict(hosts=['h'], datasets=['a'], folds=[0], min_tasks=1, min_wins=1, pairs=1,
                retained_limit=1.002, guard=1.02, retained_cost=.8)
    pilot = dict(raw=1.1, scaled=1.04)
    refit = dict(raw=1., scaled=1.03)
    rec = dict(job=dict(task='a', fold=0), assessments=dict(initial=pilot, refit=refit),
               pilot_fit=1., refit_fit=1.)
    result = summarize(plan, [dict(host='h', records=[rec])])
    assert result['h151'] and not result['h152']
