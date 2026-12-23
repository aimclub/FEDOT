import pytest

from pilot_choice_transfer import decide


def example():
    pilots = dict(combined=dict(retained=100, budget=100, rate=.1, validation=.3),
                  frozen=dict(retained=70, budget=100, rate=.15, validation=.2))
    cells = {k: dict(best=p['retained'], retained=p['retained'], rate=p['rate'], paid=p['budget'],
                     loss=p['validation']) for k, p in pilots.items()}
    return pilots, dict(cells=cells, classes=9, export='frozen', outer={})


def test_cap_and_cost():
    pilots, ref = example()
    assert decide(pilots, ref) == dict(selected='frozen', extra=True, rounds=270)
    assert decide(pilots, dict(ref, classes=10)) == dict(selected='combined', extra=False, rounds=200)


def test_refuse_outer_and_signal_mismatch():
    pilots, ref = example()
    with pytest.raises(AssertionError):
        decide(pilots, dict(ref, outer={'score': .1}))
    ref['cells']['frozen']['loss'] = .4
    with pytest.raises(AssertionError):
        decide(pilots, ref)
