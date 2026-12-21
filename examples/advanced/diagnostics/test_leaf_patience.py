import pytest

from leaf_patience import evaluate, stop, summarize


def test_ties_and_recovery():
    assert stop([.6]*31) == (11, 1)
    assert stop([.6]*10+[.5]*31) == (24, 11)
    r = evaluate(dict(values=[.6]*11+[.5]*31, retained=12))
    assert r == dict(paid=11, kept=1, rounds=42, retained=12, ratio=1.2)


def test_late_improvement_and_cap():
    v = [100-i for i in range(70)]+[32]*30
    assert stop(v) == (100, 70)
    assert stop([1.0, .9, .8]) == (3, 3)


@pytest.mark.parametrize('bad', [dict(values=[.3]*30, retained=1),
                                 dict(values=[float('nan')]*31, retained=1),
                                 dict(values=[.3]*31, retained=2)])
def test_bad_baseline(bad):
    with pytest.raises(AssertionError):
        evaluate(bad)


def test_weights_and_guard():
    rows = {i: evaluate(dict(values=[.3]*31, retained=1)) for i in range(32)}
    weights = {i: 1 for i in rows}
    assert summarize(rows, weights)['passed']
    rows[0] = evaluate(dict(values=[.6]*11+[.5]*31, retained=12))
    weights[0] = 10
    result = summarize(rows, weights)
    assert not result['passed'] and result['changed'] == 1
    assert result['tree_equivalent_saved'] == pytest.approx(1-(31*11+110)/(31*31+420))
