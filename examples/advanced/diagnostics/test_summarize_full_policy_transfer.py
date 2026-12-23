import pytest

from summarize_full_policy_transfer import checked


def test_reuse_costs():
    pilot = dict(n=3000, classes=2, cells=dict(combined=dict(retained=100, paid=100, seconds=2.)))
    score = dict(logloss=.3, competition=.2)
    ref = dict(n=3000, classes=2, amlb_export=dict(paired=dict(combined=score)),
               cells=dict(combined=dict(retained=100, budget=100, seconds=3.)))
    row = dict(job=dict(mode='shared'), status='reuse')
    same = checked(row, pilot, ref, [3000, 2, 1177, 100])
    assert same['candidate'] == same['base']
    assert same['candidate_cost']['rounds'] == 100 and same['paid_cost']['rounds'] == 200
    with pytest.raises(AssertionError):
        checked(row, pilot, ref, [3000, 2, 1176, 100])
    row['job']['mode'] = 'paid'
    paid = checked(row, pilot, ref, [3000, 2, 1176, 100])
    assert paid['paid_cost'] == paid['candidate_cost']
