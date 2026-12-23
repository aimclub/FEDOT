import pytest

from audit_rate_campaign import calls


def test_reuse_not_counted():
    r = dict(status='reuse', job={'mode': 'paid'})
    assert calls(99, r) == 0
    with pytest.raises(AssertionError):
        calls(84, r)
    with pytest.raises(AssertionError):
        calls(99, dict(r, cells={}))


def test_horizon_reuse():
    r = dict(status='valid', seconds=1, shared=True,
             cells=dict(joint_refit=dict(budget=20), matched=dict(budget=20)))
    assert calls(93, r) == 2
    r['cells']['matched']['budget'] = 19
    with pytest.raises(AssertionError):
        calls(101, r)
    assert calls(101, dict(r, shared=False)) == 3
