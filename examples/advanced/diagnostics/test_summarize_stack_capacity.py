import pytest

from summarize_stack_capacity import ARMS, summarize


def test_coverage_metrics_and_missing():
    plan = dict(tasks=[dict(name=str(i)) for i in range(39)])
    audits = [dict(verified=1506, results={}) for _ in range(3)]
    for i in range(39):
        scores = {k: .23 if k == 'D' else .25 for k in ARMS}
        audits[i % 3]['results'][str(i)] = dict(status='valid', scores=scores,
                                                metric='1-auc' if i % 2 else 'logloss')
    summary = summarize(plan, audits, {'0': {'H43': ('logloss', .27)}})
    assert summary['primary_passed']
    assert summary['pairs']['D vs H43']['logloss']['n'] == 1
    assert summary['pairs']['D vs C']['1-auc']['auc_gain'] == pytest.approx(.02)
    assert summary['pairs']['D vs C']['logloss']['loss_ratio'] == pytest.approx(.92)
    for i in range(8):
        audits[i % 3]['results'][str(i)] = dict(status='failed')
    assert not summarize(plan, audits, {})['primary_passed']
    audits[0]['results'].pop('0')
    with pytest.raises(AssertionError):
        summarize(plan, audits, {})
