import sys
import json
import numpy as np
import pytest
from isometric_frontend import ITEM, compact, gram_error, run, recheck


def test_isometry():
    x = np.arange(60).reshape(10, 6)
    twin = np.hstack([x, x])
    assert gram_error(twin, compact(x)) < 1e-12
    assert gram_error(twin, x) > .4


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT runtime')
def test_small(tmp_path):
    source = tmp_path/'synthetic.csv'
    x = np.random.RandomState(104814).normal(size=(90, 6))
    np.savetxt(source, np.column_stack((np.arange(90), x, np.arange(90) % 3)),
               delimiter=',', fmt=['%d']+['%.14f']*6+['%d'])
    run(tmp_path, source)
    record = json.loads((tmp_path/'0.json').read_text())
    recheck(tmp_path, source, 0, ITEM['key'], record['fitness'])
    for i in range(6):
        with np.load(tmp_path/f'block-{i}.npz') as block:
            x = block['before']
            assert gram_error(np.hstack([x, x]), block['after']) < 1e-12
