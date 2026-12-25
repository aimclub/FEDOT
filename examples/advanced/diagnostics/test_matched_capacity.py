import pytest

from audit_matched_capacity import compare, curve


def test_matched():
    a, b = [3., 2.], [4., 3., 1.]
    result = compare(a, b)
    assert result['matched'] == 1.5 and result['total'] == .5
    assert result['extra'] == pytest.approx(1/3)
    assert compare(b, a)['extra'] == 3.
    assert compare(a, a)['extra'] == 1.


def test_endpoint():
    native = dict(seconds=85, evaluated=2, it=2, leaves=28, stopped=True)
    rec = dict(seconds=85, curve={'valid_0': {'multi_logloss': [1.]}},
               scores={'valid_0': {'multi_logloss': .8}}, params=dict(num_leaves=28),
               rounds=2, loss=.8, best=2, evaluated=2)
    assert curve(rec, native) == [1., .8]
    with pytest.raises(AssertionError):
        curve(dict(rec, loss=.7), native)
    with pytest.raises(AssertionError):
        curve(dict(rec, best=1), native)
