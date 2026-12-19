import numpy as np
import pytest

from branch_alias import compare, decision, route


def test_earliest_same_head_and_direction():
    keys = ['(/n_scaling;)/n_lda', '((/n_normalization;)/n_scaling;)/n_lda',
            '((/n_scaling;)/n_normalization;)/n_lda', '((/n_normalization;)/n_scaling;)/n_dt',
            '(/n_scaling;)/n_dt']
    assert route(keys) == [0, 0, 2, 3, 3]


def test_keep_parallel_multiplicity():
    keys = ['(/n_pca;;/n_scaling;)/n_knn', '((/n_normalization;)/n_scaling;;/n_pca;)/n_knn',
            '(/n_scaling;)/n_knn', '((/n_normalization;)/n_scaling;;/n_scaling;)/n_knn']
    assert route(keys) == [0, 0, 2, 3]


def test_row_integrity_and_thresholds():
    a = dict(ids=[5], target=[0], classes=[0, 1], p=np.array([[.501, .499]]))
    b = dict(a, p=np.array([[.499, .501]]))
    with pytest.raises(AssertionError):
        compare(a, dict(b, ids=[6]))
    row = dict(relative=.01, folds=[compare(a, a)]*3)
    assert decision([row]*3, True)
    assert not decision([row]*2, True)
    assert not decision([row]*3, False)
    assert not decision([dict(row, relative=-.011)]*3, True)
    assert not decision([dict(row, folds=[compare(a, b)]*3)]*3, True)
