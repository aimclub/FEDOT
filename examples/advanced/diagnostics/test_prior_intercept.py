import numpy as np
import pytest

from prior_intercept import adjust, parts, weighted_loss


def test_disjoint_offsets():
    q = np.full(97, .01)
    p, before = adjust(q, .04)
    assert np.allclose(p, .04)
    a, b = parts(len(q))
    q[a] = .25
    p, after = adjust(q, .04)
    assert after[1]['offset'] == before[1]['offset']
    assert after[0]['offset'] < 0 and p[b].mean() < .01
    with pytest.raises(AssertionError):
        adjust(q, 1.)


def test_weighted():
    m = dict(rare_loss=1.1, common_loss=.1)
    assert weighted_loss(m, .25, 1) == pytest.approx(.3)
    assert weighted_loss(m, .25, 2) == pytest.approx(.1 + 1 / 3)
    assert weighted_loss(m, .25, .5) == pytest.approx(.1 + 1 / 9)
