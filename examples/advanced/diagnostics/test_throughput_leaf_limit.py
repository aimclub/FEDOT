import sys
import numpy as np
import pandas as pd
import pytest

from run_throughput_leaf_limit import summarize
from throughput_leaf_limit import audit, experiment, limits, partition


def test_limits():
    assert limits(299655, 355) == dict(control=128, support=28)
    assert limits(5000, 2) == dict(control=16, support=16)
    assert limits(70, 5)['support'] == 2
    tr, va = partition(np.arange(1000) % 10)
    assert len(tr) == 800 and len(va) == 200 and not np.intersect1d(tr, va).size


def test_skip():
    row = dict(status='valid', cells=dict(control=dict(loss=.999, seconds=2, stopped=True),
                                         control_refit=dict(loss=1., seconds=1.),
                                         support_refit=dict(loss=.98)))
    rows = [dict(row, job=dict(fold=f)) for f in range(10)]
    assert summarize(rows)['support_passed'] and summarize(rows)['skip_passed']
    assert not summarize(rows[:-1])['complete']
    row['cells']['control']['stopped'] = False
    assert not summarize(rows)['skip_passed']


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the host runtime')
def test_four_fits(tmp_path):
    x = pd.DataFrame(np.random.RandomState(104922).normal(size=(450, 6)), columns=list('abcdef'))
    y = np.arange(400) % 10
    p, _ = experiment(x[:400], y, x[400:], tmp_path, 1)
    assert p.shape == (50, 10)
    rec = audit(tmp_path)
    assert rec['order'] == ['support', 'control'] and len(rec['cells']) == 4
