import numpy as np
import pytest

from rare_prior_shift import replay, simulate, solve


def test_separated_and_flat():
    q = np.r_[np.zeros(95), np.ones(5)]
    assert solve(q, .3) == pytest.approx(.05)
    assert solve(np.full(70, .03), .03) == .03
    assert solve(np.full(70, .02), .03) < 1e-12
    assert solve(np.full(70, .04), .03) > 1 - 1e-12


def test_simulated_batches():
    y = np.arange(100) % 10 == 0
    idx = np.arange(100)
    for s, n, k in [(.5, 95, 5), (1, 100, 10), (2, 55, 10)]:
        batch = simulate(idx, y, s)
        assert len(batch) == n and y[batch].sum() == k
    results = replay(.02 + y * .5, y, .1)
    assert len(results['1']['estimates']) == 3
    assert results['2']['raw']['rare'] == results['0.5']['raw']['rare']
