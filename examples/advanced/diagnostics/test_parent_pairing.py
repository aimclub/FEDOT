import sys
from types import SimpleNamespace

import pytest
from parent_pairing import check, protect, replay


@pytest.mark.parametrize('values', [[1], [1, 2], [2, 3, 1], [1, 2, 3], [3, 3, 3], [1, 3, 2, 4]])
def test_batch(values):
    rows = {str(i): [v, .2] for i, v in enumerate(values)}
    parents = [SimpleNamespace(uid=u, fitness=SimpleNamespace(values=v)) for u, v in rows.items()]
    ids = list(rows)
    selected = [p.uid for p in protect(parents)]
    assert [p.uid for p in parents] == ids
    n = len(rows) if len(rows) == 1 else len(rows)//2*2
    check(rows, ids[:n], selected[:n])


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen GOLEM')
def test_controller():
    rows = {'a': [.5, .2], 'b': [.5, .3], 'c': [.4, .4]}
    result = check(rows, replay(rows, False), replay(rows, True))
    assert result['lost_best'] and result['alternative'] == 'b'
    rows['d'] = [.6, .2]
    assert replay(rows, True) == replay(rows, False) == list(rows)
