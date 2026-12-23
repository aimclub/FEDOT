import pytest

from sampled_support import eligible


def test_sampling():
    assert eligible([1177, 3000])
    assert not eligible([1176, 3000]) and not eligible([20000, 20000, 1176])
    with pytest.raises(AssertionError):
        eligible([0, 100000])
