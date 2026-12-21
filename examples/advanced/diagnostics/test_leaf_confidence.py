import numpy as np
import pytest
from leaf_confidence import choose, evaluate, nll


def test_signal_direction_and_noise():
    p = np.tile([.8, .1, .1], (100, 1))
    y = np.zeros(100, dtype=int)
    assert choose(p, y, .7)['active']
    assert not choose(p, y, 1.5)['active']
    y[80:] = 1
    assert not choose(p, y, .7)['active']
    y[30:] = 1
    assert choose(p, y, 1.5)['active']


def test_fit_half_only():
    p = np.tile([.8, .1, .1], (100, 1))
    y = np.zeros(100, dtype=int)
    left, right = np.array_split(np.random.RandomState(104869).permutation(len(y)), 2)
    y[right] = 1
    def run():
        return evaluate(p, y, dict(halves=[1.5, .7], raw=nll(p, y, 1.).mean(),
                                   crossfit=(nll(p[left], y[left], 1.5).mean()+nll(p[right], y[right], .7).mean())/2))
    first = run()
    y[left] = 1
    second = run()
    assert first['halves'][0] == second['halves'][0]
    assert first['halves'][1]['active'] and not second['halves'][1]['active']
    with pytest.raises(AssertionError):
        evaluate(p, y, dict(halves=[1.5, .7], raw=0., crossfit=0.))
