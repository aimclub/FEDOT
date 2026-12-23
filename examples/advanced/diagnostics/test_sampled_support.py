import pytest

from sampled_support import eligible, passes
from summarize_rate_transfer import aggregate


def test_sampling():
    assert eligible([1177, 3000])
    assert not eligible([1176, 3000]) and not eligible([20000, 20000, 1176])
    with pytest.raises(AssertionError):
        eligible([0, 100000])


def test_guard_is_per_task():
    pairs = {(str(t), f): 1. for t in range(38) for f in range(9)}
    pairs['0', 0] = 1.09
    assert passes(aggregate(pairs), dict(rounds=.2))
    pairs['0', 1] = 1.15
    assert not passes(aggregate(pairs), dict(rounds=.2))
