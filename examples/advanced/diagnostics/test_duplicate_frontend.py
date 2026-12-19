import sys
import numpy as np
import pytest
from duplicate_frontend import audit_blocks, run, twin


def test_right_branch_only():
    x = np.arange(24).reshape(4, 6)
    y = twin(x)
    assert np.array_equal(y[:, :3], x[:, 3:])
    assert np.array_equal(y[:, 3:], x[:, 3:])
    assert not np.shares_memory(x, y)


def test_refuse_odd_width():
    with pytest.raises(AssertionError):
        twin(np.ones((8, 3)))


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT runtime')
def test_real_twin(tmp_path):
    source = tmp_path/'synthetic.csv'
    x = np.random.RandomState(104813).normal(size=(90, 6))
    np.savetxt(source, np.column_stack((np.arange(90), x, np.arange(90) % 3)),
               delimiter=',', fmt=['%d']+['%.14f']*6+['%d'])
    run(tmp_path, source, dict(key='(/n_normalization;;/n_scaling;)/n_logit'))
    assert audit_blocks(tmp_path, source) == [12, 12, 12]
