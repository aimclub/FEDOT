import pytest

from transfer_rate_prior import profiles, decide


def test_task_exclusion_before_losses():
    rows = [('held', 0, (.2, [1]), None, 25, 2), ('held', 1, (.15, [1]), None, 30, 2)]
    assert profiles(rows, 'held') == {}
    with pytest.raises(AssertionError):
        decide('held', (.15, [1]), {('held', .15): ([1], -.1)}, True)


def test_one_vote_per_task_and_rate():
    def case(name, score):
        return (name, 0, (.15, [1]), dict(control_refit=dict(loss=1.), adaptive_refit=dict(loss=score)), 5, 2)

    d = profiles([case('a', .9)] * 9 + [case('b', 1.), case('c', 1.1)], 'x')
    d['z', .2] = ([0], -1.)
    assert decide('x', (.15, [1]), d, True) == (False, ['a', 'b', 'c'])
    assert decide('x', (.2, [1]), d, True) == (False, [])


def test_direction_and_ties():
    d = {(str(i), .075): ([i], -1 if i < 2 else 1) for i in range(5)}
    assert decide('x', (.075, [0]), d, True) == (True, ['0', '1', '2'])
    assert not decide('x', (.075, [0]), d, False)[0]
    assert decide('x', (.1, [0]), d, True) == (False, [])
