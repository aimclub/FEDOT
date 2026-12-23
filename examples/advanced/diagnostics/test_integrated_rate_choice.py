from integrated_rate_choice import route


def test_precedence():
    assert route(10, 1400, None) == ('joint', False)
    assert route(9, 1177, None) == ('fixed', False)


def test_pilot_only_on_remaining_cases():
    p = dict(control=dict(rate=.1, retained=100, budget=100, validation=1.),
             adaptive=dict(rate=.2, retained=50, budget=80, validation=.95))
    assert route(9, 1176, p) == ('adaptive', True)
    p['control']['retained'] = 99
    assert route(2, 1, p) == ('control', False)
