import pytest

from leaf_choice_cost import compare, summarize


def fixture():
    return dict(native=dict(values=[.6]*25+[.3, .4], retained=27),
                schedule=dict(values=[.6]*25+[.35]*30, retained=26))


def test_charge_and_retained_loss():
    row = compare(fixture(), 'native')
    assert row['rounds'] == dict(native=27, schedule=55, probe=52)
    result = summarize([row], 'schedule')
    assert result['losses'] == result['more_than_two_percent_worse'] == 1
    assert result['ratio'] == pytest.approx(.4/.35)
    assert summarize([row], 'native')['ties'] == 1


def test_prefix_and_bounds():
    models = fixture()
    with pytest.raises(AssertionError):
        compare(models, 'schedule')
    models['schedule']['values'][24] = .5
    assert compare(models, 'schedule')['rounds']['probe'] == 80
    models['native']['retained'] = 28
    with pytest.raises(AssertionError):
        compare(models, 'schedule')
