import pytest

from pilot_rate_choice import choose, evaluate


def signal(retained, rate, score=.98):
    return dict(control=dict(rate=.1, retained=retained, budget=100, validation=1.),
                adaptive=dict(rate=rate, retained=40, budget=70, validation=score))


def test_direction():
    for retained in (99, 100):
        for rate in (.075, .15, .2):
            pilots = signal(retained, rate)
            assert choose(pilots, False) == ('adaptive', True)
            assert choose(pilots, True) == (('adaptive', True) if (retained == 100) == (rate > .1)
                                            else ('control', False))
    assert choose(signal(100, .15, 1.), True) == ('control', True)
    assert choose(dict(control=pilots['control']), False) == ('control', False)


def test_no_assessment_signal():
    pilots = signal(100, .15)
    pilots['adaptive']['loss'] = .3
    with pytest.raises(AssertionError):
        choose(pilots, False)


def test_shared_and_charged():
    pilots = signal(99, .15)
    p = dict(pilots=pilots, task='t', fold=0, part=0, split=[[80], [20]])
    cells = {}
    for name, a in pilots.items():
        cells[name] = dict(rate=a['rate'], budget=a['budget'], rounds=a['retained'])
        cells[name + '_refit'] = dict(rate=a['rate'], budget=a['retained'], loss=1 if name == 'control' else 1.2)
    r = dict(status='valid', cells=cells, k=3, assess=10, splits={'': p['split']})
    a = evaluate([(p, r)], False)
    assert a['costs']['choice_rounds'] == 210 and a['costs']['choice_trees'] == 630
    assert a['improved_choices'] == 0 and a['result']['value'] == pytest.approx(1.2)
    assert evaluate([(p, r)], True)['costs']['choice_rounds'] == 199
    pilots['adaptive']['validation'] = 1.1
    assert evaluate([(p, r)], False)['costs']['choice_rounds'] == 269
