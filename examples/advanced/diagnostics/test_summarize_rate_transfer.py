import pytest

from summarize_rate_transfer import aggregate, capped, summarize


def test_tasks_weighted_equally():
    pairs = {('a', 0): .8, ('a', 1): .8, ('b', 0): 1.25}
    out = aggregate(pairs)
    assert out['value'] == pytest.approx(1) and out['wins'] == out['losses'] == 1
    auc = aggregate({('a', 0): .03, ('b', 0): -.01}, True)
    assert auc['value'] == pytest.approx(.01) and auc['wins'] == 1


def test_class_cap_never_raises_rate():
    def rule(k, rate):
        return capped(dict(export='frozen', classes=k, cells=dict(frozen=dict(rate=rate))))
    assert rule(9, .15) == rule(10, .075) == 'frozen'
    assert rule(10, .15) == rule(100, .2) == 'combined'


def test_separate_outcomes():
    def case(i):
        return dict(status='valid', export='frozen', classes=10 if i < 4 else 2, outer={},
                    cells=dict(combined=dict(loss=1.), frozen=dict(loss=1.04 if i < 4 else .95, rate=.15),
                               decay=dict(loss=1.03 if i == 0 else .97, paid=51)))
    rows = {(str(i), f): case(i) for i in range(38) for f in range(9)}
    result = summarize(rows)
    assert result['h73']['passed'] and result['h75']['passed'] and not result['h74']['passed']
    rows['0', 0]['cells'].pop('decay')
    assert summarize(rows)['h74']['primary']['pairs'] == 341
    rows['1', 0]['outer'] = {'bad': 1}
    with pytest.raises(AssertionError):
        summarize(rows)
