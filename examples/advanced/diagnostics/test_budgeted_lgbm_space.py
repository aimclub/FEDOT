from copy import deepcopy
import os
from pathlib import Path
import pytest
from budgeted_lgbm_space import selected_keys,check_proposal,limited_space


@pytest.mark.parametrize('value',[True,0,-1,1.5])
def test_invalid_budget(value):
    with pytest.raises(ValueError):selected_keys(value)


def test_scope_and_large_budget_passthrough():
    assert selected_keys(4)==selected_keys(30)==('colsample_bytree','num_leaves')
    assert selected_keys(31) is None and limited_space([],31) is None


def test_undeclared_parameter_change_rejected():
    native=[dict(operation='lgbm',params={'use_eval_set':True},parents=[1]),dict(operation='scaling',params={},parents=[])]
    good=deepcopy(native);good[0]['params'].update(colsample_bytree=.7,num_leaves=31)
    check_proposal(native,good)
    bad=deepcopy(good);bad[0]['params']['min_data_in_leaf']=29
    with pytest.raises(ValueError):check_proposal(native,bad)
    assert native[0]['params']=={'use_eval_set':True}


@pytest.mark.skipif(not os.environ.get('FEDOT_H34_STAGE'),reason='isolated framework host')
def test_actual_tuner_and_saved_probability_corruption(tmp_path):
    import numpy as np
    import shutil
    from budgeted_lgbm_probe import worker,audit_cell
    out=tmp_path/'original';out.mkdir()
    worker(Path(os.environ['FEDOT_H34_STAGE']),out,smoke=True)
    assert audit_cell(out,smoke=True)['valid_cv']==6
    broken=tmp_path/'damaged';shutil.copytree(out,broken)
    path=broken/'observation/cv/001/prediction-0.npz'
    with np.load(path,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    data['probs'][0,0]=float('nan')
    with path.open('wb') as f:np.savez_compressed(f,**data)
    with pytest.raises(AssertionError):audit_cell(broken,smoke=True)
