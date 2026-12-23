from copy import deepcopy

import pytest

from summarize_matched_horizon import check


def test_horizon():
    c = dict(seconds=1., loss=.2, rounds=50, budget=50, rate=.1)
    names = ('control', 'control_refit', 'smooth', 'smooth_refit', 'matched', 'joint', 'joint_refit')
    row = dict(status='valid', n=1000, assess=250, splits={}, k=10, shared=True,
               cells={n: c.copy() for n in names})
    ref = deepcopy(row)
    check(row, ref)
    row['cells']['matched']['loss'] = .19
    with pytest.raises(AssertionError):
        check(row, ref)
    row['shared'] = False
    row['cells']['joint'].update(rounds=45)
    row['cells']['joint_refit'].update(rounds=45, budget=45)
    check(row, ref)
    row['cells']['matched']['budget'] = 51
    with pytest.raises(AssertionError):
        check(row, ref)
