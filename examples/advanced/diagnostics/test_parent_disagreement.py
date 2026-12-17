import numpy as np
import pytest
from parent_disagreement import distance


def test_reallocation():
    a = np.array([[.9, .1], [.5, .5]])
    b = np.array([[.8, .2], [.4, .6]])
    assert distance(a, b)['changed'] == 1
    assert distance(a, b)['tv'] == pytest.approx(.1)
    assert distance(a, a)['tv'] == 0


def test_reject_invalid():
    with pytest.raises(AssertionError):
        distance(np.ones((2, 2)), np.ones((2, 2)))
