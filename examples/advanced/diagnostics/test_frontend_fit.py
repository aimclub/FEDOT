import json
import sys
import numpy as np
import pytest
from sklearn.metrics import log_loss

from frontend_fit import evaluate, recheck, score, select


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_extreme_scores(dtype):
    y = np.arange(3)
    p = np.array([[1, 0, 0], [.2, 0, .8], [.1, .2, .7]], dtype=dtype)
    assert abs(score(p, y)-log_loss(y, p)) < 1e-10


def test_order():
    keys = ['(/n_scaling;)/n_dt', '(/n_normalization;)/n_dt', '(/n_pca;)/n_dt', '(/n_pca;)/n_rf']
    rows = {f'{arm}-{gen}': dict(recorded=keys, optimal=[], exclusive=keys)
            for gen in range(1, 4) for arm in ('original', 'guard')}
    assert [r['key'] for r in select(rows, {keys[0]}, 3)] == [keys[1], keys[3], keys[2]]
    with pytest.raises(ValueError):
        select(rows, set(), 5)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT runtime')
def test_small_cv(tmp_path):
    source = tmp_path/'synthetic.csv'
    x = np.random.RandomState(104812).normal(size=(90, 6))
    np.savetxt(source, np.column_stack((np.arange(90), x, np.arange(90) % 3)),
               delimiter=',', fmt=['%d']+['%.14f']*6+['%d'])
    item = dict(key='(/n_normalization;;/n_scaling;)/n_lda')
    evaluate(tmp_path, source, [item])
    result = json.loads((tmp_path/'0.json').read_text())
    assert result['fits'] == [[0, k, 8] for k in range(3)]
    assert len(recheck(tmp_path, source, 0, item['key'], result['fitness'])) == 3
