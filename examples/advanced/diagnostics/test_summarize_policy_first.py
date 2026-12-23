import pytest

from summarize_policy_first import checked, compare


def test_reuse_and_order():
    c = dict(loss=.2, budget=100, rounds=100, fit_seconds=1.)
    r = dict(status='valid', seconds=5., k=2, n=2400, assess=600,
             splits={'': [[1920, 'a'], [480, 'b']], '_refit': [[2400, 'c'], [0, None]]},
             decision=dict(skip=True, high=False, rare=False, chosen='fixed', counts=[1200, 1200]),
             cells=dict(control=c, control_refit=c, fixed_refit=c),
             fit_order=['fixed_refit', 'control'], aliases={'control_refit': 'fixed_refit'})
    checked(r, r)
    result = compare({('fixture', 0): r}, 'integrated', 'paid')
    assert result['savings']['seconds'] == .5 and not result['passed']
    r['fit_order'].reverse()
    with pytest.raises(AssertionError):
        checked(r, r)


def test_one_missing_task():
    c = dict(loss=.2, budget=100, rounds=100, fit_seconds=1.)
    r = dict(k=2, decision=dict(skip=False, chosen='control', rare=True),
             cells=dict(control=c, control_refit=c, joint=c, joint_refit=dict(c, loss=.19)))
    rows = {(t, f): r for t in range(2) for f in range(9)}
    assert compare(rows, 'rare', 'paid', 'rare')['passed']
    rows.popitem()
    assert not compare(rows, 'rare', 'paid', 'rare')['passed']
