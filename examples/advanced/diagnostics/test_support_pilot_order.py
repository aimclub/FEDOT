from support_pilot_order import order


def test_support_boundary():
    pilots = dict(control=dict(rate=.1, retained=73, validation=.21, budget=100),
                  adaptive=dict(rate=.15, retained=100, validation=.20, budget=100))
    assert order(pilots, [1176, 5000]) == ('control', ['control'])
    assert order(pilots, [1177, 5000]) == ('adaptive', ['adaptive'])


def test_second_still_allowed():
    pilots = dict(control=dict(rate=.1, retained=73, validation=.21, budget=100),
                  adaptive=dict(rate=.15, retained=68, validation=.24, budget=98))
    assert order(pilots, [1177, 5000]) == ('control', ['adaptive', 'control'])
