import numpy as np
import pytest

from cross_temperature import crossfit, verify, loss


def test_crossfit_labels():
    rng = np.random.RandomState(9)
    p = rng.dirichlet(np.ones(7), 151)
    y = np.arange(len(p)) % 7
    adjusted, rows = crossfit(p, y, 42)
    test = np.random.RandomState(42).permutation(len(p))[:76]
    other = y.copy()
    other[test] = p[test].argmax(1)
    result, _ = crossfit(p, other, 42)
    assert np.array_equal(adjusted[test], result[test])
    betas = np.array([r['beta'] for r in rows])
    assert verify(p, y, 42, adjusted, betas) == rows
    with pytest.raises(AssertionError):
        verify(p, y, 42, adjusted, np.ones(2))
    adjusted[1] = p[1]
    with pytest.raises(AssertionError):
        verify(p, y, 42, adjusted, betas)


def test_underconfident():
    p = np.tile([.6, .2, .2], (40, 1))
    y = np.zeros(40, dtype=int)
    adjusted, rows = crossfit(p, y, 104949)
    assert min(r['beta'] for r in rows) > 1.99
    assert loss(adjusted, y) < loss(p, y)
    with pytest.raises(AssertionError):
        crossfit(p*2, y, 104949)
