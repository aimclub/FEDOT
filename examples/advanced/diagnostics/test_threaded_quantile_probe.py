import json
import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.threaded_quantile_probe import cell,audit_cell,ARMS,base


def test_actual_backends_same_standard_and_readonly_guard(tmp_path):
    rng=np.random.RandomState(104773);x=rng.normal(size=(102,5));x[:,0]=np.exp(2*x[:,0]);y=np.arange(102)%3
    x[:,1]+=y;frame=pd.DataFrame(x,columns=[f'f{i}' for i in range(5)])
    for arm in ARMS:
        out=tmp_path/arm;out.mkdir();cell(frame,y,out,arm,2,base.CELL_BUDGET)
        audit_cell(frame,y,out,arm,2,base.CELL_BUDGET)
    with np.load(tmp_path/ARMS[0]/'arrays.npz') as a,np.load(tmp_path/ARMS[1]/'arrays.npz') as b:
        assert np.array_equal(a['probabilities'],b['probabilities'])
    out=tmp_path/ARMS[1];r=json.loads((out/'execution.json').read_text())
    (out/'original-execution.json').write_text(json.dumps(r));r['backend']='loky'
    (out/'execution.json').write_text(json.dumps(r))
    with pytest.raises(AssertionError):audit_cell(frame,y,out,ARMS[1],2,base.CELL_BUDGET)


def test_no_unknown_arm_or_quality_based_allocation():
    from examples.advanced.diagnostics.threaded_quantile_probe import representation
    with pytest.raises(AssertionError):representation('other')
    assert base.paired_allowance(3.)==3.75
