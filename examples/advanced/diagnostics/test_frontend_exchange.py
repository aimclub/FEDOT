import sys
import pytest
from frontend_exchange import canonical, exchange, tree, runtime, validated

A = '(/n_scaling;;/n_normalization;)/n_knn'
B = '((/n_scaling;)/n_pca;)/n_logit'


def test_exchange_unequal_arity_and_reverse():
    a, b = tree(A), tree(B)
    x, y = exchange(a, b)
    assert x == ('knn', b[1]) and y == ('logit', a[1])
    assert exchange(x, y) == (a, b)


def test_same_head_no_new_graph():
    a = tree(A)
    b = tree(B.replace('logit', 'knn'))
    assert exchange(a, b) == (b, a)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT')
def test_adapter():
    x, y = validated(runtime(), A, B)
    assert canonical(tree(x)) == canonical(('knn', tree(B)[1]))
    assert canonical(tree(y)) == canonical(('logit', tree(A)[1]))
