import sys
import numpy as np
import pytest

from live_parent_search import audit_arm, pairing, worker


def test_preserve_rare_root_and_best():
    rows = {k: [v, .2] for k, v in enumerate([.7, .8, .2, .4, .1])}
    family = dict(enumerate(['rf', 'lda', 'rf', 'logit', 'knn']))
    assert pairing(rows, family, 'original') == list(rows)
    assert pairing(rows, family, 'guard') == [4, 1, 2, 3, 0]


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT and GOLEM')
def test_real_generation(tmp_path):
    seed = 104811
    x = np.random.RandomState(seed).normal(size=(90, 6))
    source = tmp_path/'synthetic.csv'
    np.savetxt(source, np.column_stack((np.arange(90), x, np.arange(90) % 3)), delimiter=',',
               fmt=['%d']+['%.14f']*6+['%d'])
    worker(tmp_path, 'guard', source, seed, 1)
    result = audit_arm(tmp_path, 'guard', source, seed, 1)
    assert result['fits'] == 27 and not result['lost']
