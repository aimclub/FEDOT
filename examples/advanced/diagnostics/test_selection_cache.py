import sys
import numpy as np
import pytest
from selection_cache import correct, worker, read


@pytest.mark.parametrize('code,active,valid', [('L', True, True), ('N', False, True),
                                                ('L', False, False), ('N', True, False)])
def test_context(code, active, valid):
    model = 'QuantileLogisticRegression' if active else 'LogisticRegression'
    assert correct(dict(graph=code, folds=[dict(active=active, model=model)]*3)) == valid


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen FEDOT runtime')
def test_warm_root(tmp_path):
    worker(tmp_path, 'split-LN', 104802, 90, smoke=True)
    records = read(tmp_path, 'LL', 104802, 90)
    assert all(map(correct, records))
    assert np.array_equal(records[0]['probs'], records[1]['probs'])
    assert records[1]['hits'][2] >= 6
    from examples.advanced.diagnostics import quantile_logit_integration as hook
    hook.uninstall_for_test()
