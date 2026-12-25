from higher_rate_first import higher_first


def test_single_pilot_without_other_score():
    first = dict(rate=.2, retained=100)
    single = dict(rate=.1, retained=20)
    assert higher_first(dict(control=single)) == ('control', ['control'])
    assert higher_first(dict(control=single, adaptive=first)) == ('adaptive', ['adaptive'])
    assert higher_first(dict(control=dict(rate=.1, retained=100), adaptive=dict(rate=.075))) == (
        'control', ['control'])


def test_tie_break():
    first = dict(rate=.1, retained=80, validation=.1)
    alt = dict(rate=.15, retained=72, validation=.1)
    assert higher_first(dict(control=first, adaptive=alt)) == ('control', ['adaptive', 'control'])
    alt.update(rate=.075, validation=.09)
    assert higher_first(dict(control=first, adaptive=alt)) == ('adaptive', ['control', 'adaptive'])
