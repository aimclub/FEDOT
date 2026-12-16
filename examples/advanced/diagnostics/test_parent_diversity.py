from itertools import product

from parent_diversity import family_guard, verify


def test_small_populations():
    for n in range(1, 6):
        for scores in product(range(3), repeat=n):
            for roots in product('ab', repeat=n):
                rows = dict(enumerate(scores))
                family = dict(enumerate(roots))
                verify(rows, family, family_guard(rows, family))


def test_unique_best_from_repeated_root():
    rows = dict(a=[.3, .2], b=[.6, .2], c=[.1, .2])
    family = dict(a='rf', b='knn', c='rf')
    assert family_guard(rows, family) == ['c', 'b']
