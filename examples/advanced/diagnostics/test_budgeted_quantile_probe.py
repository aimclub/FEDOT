import json
import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.budgeted_quantile_probe import (
    continuation, cell, audit_cell, sha, CELL_BUDGET)


def test_paid_clock_and_no_extra_trial_when_no_room_or_converged():
    assert continuation(4., 2., 100, False, budget=8.) == 119
    assert continuation(8., 2., 100, False, budget=8.) == 0
    assert continuation(2., 1., 80, True, budget=8.) == 0
    assert continuation(1., .01, 100, False, budget=8.) == 900


@pytest.mark.parametrize('elapsed,seconds,used', [(float('nan'),1.,100),(1.,0.,100),(1.,1.,101)])
def test_bad_calibration_rejected(elapsed,seconds,used):
    with pytest.raises(ValueError): continuation(elapsed,seconds,used,False)


def test_actual_fit_readonly_audit_and_corruption(tmp_path):
    rng=np.random.RandomState(104771)
    x=rng.normal(size=(90,6)); x[:,0]=np.exp(2*x[:,0]); y=np.arange(90)%3
    x[:,1]+=y; frame=pd.DataFrame(x)
    # Portable JSON feature names; no H38/main-data evaluation during preflight.
    frame.columns=[f'x{i}' for i in range(6)]
    for side in ['standard','quantile']:
        out=tmp_path/side; out.mkdir(); cell(frame,y,out,side,1)
        a=audit_cell(frame,y,out,side,1)
        assert np.isfinite(a['loss']) and a['total_iterations']<=1000
    out=tmp_path/'quantile'; r=json.loads((out/'result.json').read_text())
    (out/'original-result.json').write_text(json.dumps(r))
    r['continuation_limit']+=1
    (out/'result.json').write_text(json.dumps(r))
    with pytest.raises(AssertionError): audit_cell(frame,y,out,'quantile',1)
    r=json.loads((out/'original-result.json').read_text())
    with np.load(out/'arrays.npz') as z: arrays={k:z[k].copy() for k in z.files}
    (out/'original-arrays.npz').write_bytes((out/'arrays.npz').read_bytes())
    arrays['coef'][0,0]+=1
    np.savez_compressed(out/'arrays.npz',**arrays)
    r['npz_sha256']=sha(out/'arrays.npz'); (out/'result.json').write_text(json.dumps(r))
    with pytest.raises(AssertionError): audit_cell(frame,y,out,'quantile',1)
