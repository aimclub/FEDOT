import json
import time
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, _logistic
from sklearn.model_selection import StratifiedKFold
from examples.advanced.diagnostics.deadline_logistic import fit_deadline, ORIGINAL_PATH
from examples.advanced.diagnostics.deadline_quantile_probe import (
    cell,audit_cell,paired_allowance,PARAMS,CELL_BUDGET,sha)
from examples.advanced.diagnostics.skew_quantile_probe import SkewRepresentation


def fixture():
    rng=np.random.RandomState(104772);x=rng.normal(size=(96,5));x[:,0]=np.exp(2*x[:,0]);y=np.arange(96)%3
    x[:,1]+=.6*y
    return pd.DataFrame(x,columns=[f'f{i}' for i in range(5)]),y


def test_allowance_uses_only_control_clock_and_never_increases_ceiling():
    assert paired_allowance(2.)==2.5 and paired_allowance(20.)==CELL_BUDGET
    for bad in [0.,-1.,float('nan'),float('inf')]:
        with pytest.raises(ValueError):paired_allowance(bad)


def test_callback_returns_last_iterate_and_restores_hook(tmp_path):
    frame,y=fixture();model=LogisticRegression(**PARAMS);start=time.monotonic()
    fit_deadline(model,frame.to_numpy(),y,deadline=start-1,started=start,trace_dir=tmp_path)
    trace=json.loads((tmp_path/'optimizer.json').read_text())
    assert trace['budget_stopped'] and trace['status']==99 and trace['nit']==1
    assert model.n_iter_.tolist()==[1] and np.isfinite(model.predict_proba(frame)).all()
    assert _logistic._logistic_regression_path is ORIGINAL_PATH


def test_no_stop_matches_original_and_readonly_audit_rejects_corruption(tmp_path):
    frame,y=fixture()
    for side in ['standard','quantile']:
        out=tmp_path/side;out.mkdir();cell(frame,y,out,side,0,CELL_BUDGET)
        result=audit_cell(frame,y,out,side,0,CELL_BUDGET)
        assert result['converged'] and not result['budget_stopped']
    train,valid=list(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))[0]
    rep=SkewRepresentation(False).fit(frame.iloc[train]);model=LogisticRegression(**PARAMS)
    model.fit(rep.transform(frame.iloc[train]),y[train])
    with np.load(tmp_path/'standard/arrays.npz') as z:
        assert np.array_equal(model.predict_proba(rep.transform(frame.iloc[valid])),z['probabilities'])
    out=tmp_path/'quantile';original=(out/'optimizer.json').read_text()
    (out/'original-optimizer.json').write_text(original)
    r=json.loads(original);r['budget_stopped']=True
    (out/'optimizer.json').write_text(json.dumps(r))
    metadata=json.loads((out/'result.json').read_text());(out/'original-result.json').write_text(json.dumps(metadata))
    metadata['optimizer_json_sha']=sha(out/'optimizer.json');(out/'result.json').write_text(json.dumps(metadata))
    with pytest.raises(AssertionError):audit_cell(frame,y,out,'quantile',0,CELL_BUDGET)
