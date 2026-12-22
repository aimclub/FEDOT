import pytest

from summarize_support_transfer import charge, report


def test_reuse():
    c = dict(loss=.5, fit_seconds=1., budget=100)
    row = dict(cells=dict(control=c, control_refit=c), k=4, skip=True)
    assert charge(row, True)['trees'] == 400
    assert charge(row, False)['fit_seconds'] == 2.
    row['cells']['control_refit'] = dict(c, budget=99)
    with pytest.raises(AssertionError):
        charge(row, True)


def test_policy_budgets_and_incomplete_cohort():
    cell = dict(loss=.5, fit_seconds=1., budget=90)
    row = dict(cells=dict(control=cell, control_refit=cell, fixed=dict(cell, budget=100)), k=2, skip=True)
    pairs = {(str(t), f): row for t in range(38) for f in range(9)}
    assert report(pairs, 'h90')['passed']
    assert not report(pairs, 'h91')['passed']
    assert not report(pairs, 'h92')['passed']
    pairs.popitem()
    assert not report(pairs, 'h90')['passed']
