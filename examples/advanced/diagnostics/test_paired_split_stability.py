import pytest
from paired_split_stability import compare


def test_stability():
    x = {(t, f): (.98, 91, 10, 5) for t in range(5) for f in range(6)}
    assert compare(x, x)['passed']
    y = {k: (1.021 if k[0] == 1 else .95, 91, 10, 4) for k in x}
    assert not compare(x, y)['passed']
    y[0, 0] = (.95, 92, 10, 5)
    with pytest.raises(AssertionError):
        compare(x, y)
    with pytest.raises(AssertionError):
        compare(x, dict(list(x.items())[1:]))


def test_single_task_dominance():
    x = {(t, f): (.75 if t == 0 else 1.01, 91, 10, 5) for t in range(5) for f in range(6)}
    result = compare(x, x)
    assert result['h138']['ratio'] < .99 and result['h138']['worst_leave_one_out'] > 1
    assert not result['passed']
