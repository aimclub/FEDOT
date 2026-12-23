import pytest

from summarize_plain_horizon import check


def test_reject_mismatch():
    ref = dict(splits={'_refit': [[100, 'abc'], [0, None]]}, assess=25,
               detail=dict(joint_refit=dict(rare_count=1)),
               cells=dict(joint_refit=dict(budget=40), control_refit=dict(budget=30)))
    cell = dict(split=ref['splits']['_refit'], budget=40, rounds=40, loss=.14)
    row = dict(cells=dict(plain_long=cell),
               detail=dict(rare_count=1, rare_loss=1.1, common_loss=.1, auc=.9, ap=.7))
    check(row, ref)
    for k, v in [('budget', 41), ('rounds', 42), ('loss', .2), ('split', [[100, 'wrong'], [0, None]])]:
        with pytest.raises(AssertionError):
            check(dict(row, cells=dict(plain_long=dict(cell, **{k: v}))), ref)
