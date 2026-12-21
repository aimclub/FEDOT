import pytest

from leaf_prefix_replay import evaluate, PINS, replay


def fixture():
    return {a: dict(values=[v]*60, retained=1) for a, v in [('native', .4), ('schedule', .5)]}


def test_hidden_future_and_round_accounting():
    models = fixture()
    assert evaluate(models)['ratio'] == 1
    models['schedule']['values'][25] = .2
    result = evaluate(models)
    assert result['early'] == 'native' and result['full'] == 'schedule'
    assert result['ratio'] == 2 and result['paid_rounds'] == 85 and result['total_rounds'] == 120
    models['schedule']['values'][24] = .4
    assert evaluate(models)['early'] == 'native'
    models['schedule']['values'][24] = .3
    assert evaluate(models)['early'] == 'schedule'


@pytest.mark.parametrize('bad', [[.4]*24, [.4]*101, [.3]*32+[float('nan')]])
def test_invalid_curve(bad):
    models = fixture()
    models['native']['values'] = bad
    with pytest.raises(AssertionError):
        evaluate(models)


def test_gate():
    shards = [dict(host=h, tasks={h+str(i): fixture() for i in range(13)}) for h in PINS]
    assert replay(shards)['passed']
    for models in shards[0]['tasks'].values():
        models['schedule']['values'][-1] = .2
    assert not replay(shards)['passed']
    with pytest.raises(AssertionError):
        replay(shards[::-1])
