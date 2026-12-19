import pytest

from donor_distance import choices, contrast, summarize


def test_orientation_and_exclusion():
    ids = ['(/n_scaling;)/n_lda', '(/n_scaling;)/n_rf', '(/n_pca;)/n_knn']
    key = '(/n_pca;)/n_rf'
    deals = {'01': ids[:2], '12': [key, '(/n_scaling;)/n_knn']}
    assert choices(ids, deals, ids, 1) == {key: 2}
    assert not choices(ids, deals, ids+[key], 1)
    with pytest.raises(AssertionError):
        choices(ids, dict(deals, **{'12': deals['12'][::-1]}), ids, 1)


def test_full_coverage_including_middle_and_ties():
    options = dict(a=2, b=1, c=4, d=4)
    assert contrast(options, set('abcd')) == (('b',), ('c', 'd'))
    assert contrast(options, set('bcd')) == 'incomplete'
    assert contrast(dict(a=2, b=2), set('ab')) == 'no_range'


def test_joint_gate():
    good = dict(near_loss=.5, far_loss=.48)
    assert not summarize([])['passed']
    assert not summarize([good])['passed']
    assert summarize([good, good])['passed']
    assert not summarize([good, dict(near_loss=.5, far_loss=.505)])['passed']
