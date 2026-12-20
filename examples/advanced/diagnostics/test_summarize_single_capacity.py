import pytest

from summarize_single_capacity import ARMS, summarize


def test_fold_and_digest():
    plan = dict(hosts=['a', 'b', 'c'], folds=[1], tasks=[dict(name=str(i)) for i in range(39)])
    audits = [dict(verified=1510, host=h, results={}) for h in plan['hosts']]
    for i in range(39):
        scores = {key: .2 if key == 'primary' else .25 for key in ARMS}
        audits[i % 3]['results'][str(i)] = dict(status='valid', scores=scores, horizon_reached=i != 0,
            metric='1-auc' if i % 2 else 'logloss', label_digest='ok', choice=dict(selected='catboost'))
    out = summarize(plan, audits, {'0': {'H43': ('logloss', .2, 'ok')}})
    assert out['primary_passed'] and out['refit_short'] == ['0']
    assert out['pairs']['primary vs H43']['logloss']['ties'] == 1
    with pytest.raises(AssertionError):
        summarize(plan, audits, {'0': {'H43': ('logloss', .2, 'bad')}})
    with pytest.raises(AssertionError):
        summarize(plan, audits[::-1], {})
    for i in range(8):
        audits[i % 3]['results'][str(i)] = dict(status='failed')
    assert not summarize(plan, audits, {})['primary_passed']
