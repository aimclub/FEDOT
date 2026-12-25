import numpy as np
from pathlib import Path
import pytest

from cross_temperature import scale, beta_for
from stopping_temperature import collect, endpoint, frame, independent


def test_wrong_scale():
    p = np.tile([.6, .2, .2], (40, 1))
    y = np.zeros(40, dtype=int)
    beta = beta_for(np.log(p), y)
    independent(p, y, beta, p, scale(np.log(p), beta))
    with pytest.raises(AssertionError):
        independent(p, y, 1., p, p)
    with pytest.raises(AssertionError):
        independent(p, y, beta, p, p)


def test_rows(tmp_path):
    import sys
    if sys.platform == 'win32':
        pytest.skip('Host PyArrow')
    import pyarrow as pa
    import pyarrow.parquet as pq
    t, d = tmp_path/'tasks/1', tmp_path/'datasets/2'
    t.mkdir(parents=True)
    d.mkdir(parents=True)
    (t/'datasplits.arff').write_text('@data\nTRAIN,2,0,1\nTEST,0,0,1\nTRAIN,1,0,1\nTRAIN,0,0,0\n')
    pq.write_table(pa.table({'class': [4, 3, 5], 'x': [9, 8, 7]}), d/'dataset_2.pq')
    assert frame(tmp_path, [1, 2], 1, 2).to_dict('list') == {'x': [7, 8]}


def test_pilot():
    old = Path(__file__).resolve().parent.with_name('near-full-leaves-20261225')/'preflight/smoke1'
    if not old.exists():
        pytest.skip('Requires retained toy pilot')
    import pandas as pd
    x = pd.DataFrame(np.random.RandomState(104872).normal(size=(120, 4)), columns=list('abcd'))
    with np.load(old/'partition.npz') as data:
        p, labels, _ = collect(old, x[:90], data['y'], data['train'])
        assert endpoint(old, p, labels) > 0
        with pytest.raises(AssertionError):
            endpoint(old, p, np.zeros_like(labels))
