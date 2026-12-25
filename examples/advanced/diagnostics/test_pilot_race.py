import pytest
from pilot_race import abandon, checkpoint, evaluate


def test_equal_progress():
    for rate in [.075, .15, .2]:
        assert rate*checkpoint(rate) == 3.
    assert abandon(.1, [.2]*30, [.2]*20)
    assert not abandon(.1, [.2]*29, [.3]*20)
    assert not abandon(.1, [.2]*30, [.08, .3])
    assert not abandon(.1, [.2]*30, [.19]*20)
    with pytest.raises(AssertionError):
        abandon(.1, [.2]*30, [float('nan')])


def test_no_future_information():
    first = dict(retained=100, budget=100, rate=.1, validation=.1)
    alt = dict(retained=91, budget=100, rate=.15, validation=.05)
    case = dict(pilots=dict(control=first, adaptive=alt), prefixes=dict(control=[.2]*30, adaptive=[.3]*20))
    assert evaluate(case) == ('control', 20, True)
    alt['validation'] = .18
    assert evaluate(case) == ('control', 20, True)
    first['retained'] = 99
    assert evaluate(case) == ('control', 0, False)
    alt.update(rate=.075, validation=.07)
    case['prefixes']['adaptive'] = [.18]*40
    assert evaluate(case) == ('adaptive', 100, False)
