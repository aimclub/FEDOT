"""H41: single-pass, iteration-boundary wall-clock stop for quantile LR.

No warm restart/calibration fit. The fresh control supplies only its wall time,
not its loss, for the paired candidate allowance. Not hard realtime preemption.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from examples.advanced.diagnostics.skew_quantile_probe import (
    SkewRepresentation, data, save, sha, verify, audit_cell as audit_representation)
from examples.advanced.diagnostics.budgeted_quantile_probe import CELL_BUDGET, RESERVE
from examples.advanced.diagnostics.deadline_logistic import fit_deadline

PARAMS=dict(C=1.0,solver='lbfgs',max_iter=1000,tol=1e-4,n_jobs=8,random_state=104735)


def paired_allowance(control_seconds):
    if not math.isfinite(control_seconds) or control_seconds<=0:
        raise ValueError('Invalid contemporary control clock')
    return min(CELL_BUDGET,1.25*control_seconds)


def cell(frame,y,out,side,fold,budget):
    assert 0<budget<=CELL_BUDGET
    train,valid=list(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))[fold]
    started=time.monotonic()
    rep=SkewRepresentation(side=='quantile').fit(frame.iloc[train])
    xtrain=rep.transform(frame.iloc[train]);xvalid=rep.transform(frame.iloc[valid])
    prep_seconds=time.monotonic()-started
    if prep_seconds>=budget-RESERVE:
        raise TimeoutError('No optimizer allocation after preprocessing')
    model=LogisticRegression(**PARAMS);before=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit_deadline(model,xtrain,y[train],deadline=started+budget-RESERVE,started=started,trace_dir=out)
    fit_seconds=time.monotonic()-before;pr=model.predict_proba(xvalid)
    arrays=rep.arrays();arrays.update(train_rows=train,valid_rows=valid,truth=y[valid],classes=model.classes_,
                                    probabilities=pr,coef=model.coef_,intercept=model.intercept_)
    with (out/'arrays.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    save(out/'result.json',dict(side=side,fold=fold,columns=list(frame),dtypes=[str(t) for t in frame.dtypes],
        params=PARAMS,selected_columns=[frame.columns[i] for i in rep.selected],n_iter=model.n_iter_.tolist(),
        warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught],
        started=started,budget=budget,reserve=RESERVE,prep_seconds=prep_seconds,fit_seconds=fit_seconds,
        cell_seconds=time.monotonic()-started,model_fits=1,npz_sha256=sha(out/'arrays.npz'),
        optimizer_json_sha=sha(out/'optimizer.json'),optimizer_npz_sha=sha(out/'optimizer.npz'),
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']}))


def audit_cell(frame,y,out,side,fold,budget):
    a=audit_representation(frame,y,out,side,fold)  # frozen train-only reconstruction; no fit
    r=json.loads((out/'result.json').read_text());t=json.loads((out/'optimizer.json').read_text())
    assert r['budget']==budget and r['reserve']==RESERVE
    assert r['optimizer_json_sha']==sha(out/'optimizer.json') and r['optimizer_npz_sha']==sha(out/'optimizer.npz')
    assert t['started']==r['started'] and t['deadline']==r['started']+budget-RESERVE
    assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['prep_seconds','fit_seconds','cell_seconds'])
    callbacks=t['callbacks'];assert len(callbacks)==t['nit']==max(r['n_iter'])>0
    assert callbacks==sorted(callbacks) and all(math.isfinite(v) for v in callbacks)
    assert r['prep_seconds']<=t['entered_elapsed']<=callbacks[0]<=callbacks[-1]<=t['ended_elapsed']<=r['cell_seconds']
    assert r['cell_seconds']>=r['prep_seconds']+r['fit_seconds']
    crossed=[v for v in callbacks if v+r['started']>=t['deadline']]
    assert t['budget_stopped']==bool(crossed)
    if crossed:
        assert crossed==callbacks[-1:] and t['status']==99 and not t['success']
    else:
        assert t['status'] in [0,1,2] and t['success']==(t['status']==0)
    with np.load(out/'arrays.npz') as z, np.load(out/'optimizer.npz') as opt:
        coef=np.column_stack([z['coef'],z['intercept']]).ravel(order='F')
        assert np.array_equal(coef,opt['x'])
    a.update(converged=t['success'],budget_passed=r['cell_seconds']<=budget,budget=budget,
             budget_stopped=t['budget_stopped'],optimizer_status=t['status'],optimizer_iterations=t['nit'],
             worker_entry_seconds=t['entered_elapsed'],last_callback_seconds=callbacks[-1],optimizer_pid=t['pid'])
    return a


def audit(stage):
    count=verify(stage);frame,y=data(stage);cells={s:[] for s in ['standard','quantile']}
    for fold in range(3):
        for side in ['standard','quantile']:
            out=stage/'cells'/f'{side}-{fold}';p=json.loads((out/'process.json').read_text())
            assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=60
            r=json.loads((out/'result.json').read_text())
            assert r['environment']==dict(PYTHONPATH=str(stage/'source'),FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
            budget=CELL_BUDGET if side=='standard' else min(CELL_BUDGET,1.25*cells['standard'][fold]['cell_seconds'])
            cells[side].append(audit_cell(frame,y,out,side,fold,budget))
    b=np.asarray([r['loss'] for r in cells['standard']]);c=np.asarray([r['loss'] for r in cells['quantile']])
    bt=sum(r['cell_seconds'] for r in cells['standard']);ct=sum(r['cell_seconds'] for r in cells['quantile'])
    quality=bool(c.mean()<=.99*b.mean() and np.all(c<=1.02*b))
    budget=all(r['budget_passed'] for rows in cells.values() for r in rows)
    active=all(r['selected_features']>0 for r in cells['quantile'])
    stopping=any(r['budget_stopped'] for r in cells['quantile'])
    return dict(contract_passed=True,quality_gate_passed=quality,budget_gate_passed=budget,stop_mechanism_active=stopping,
        efficiency_gate_passed=bool(active and stopping and quality and budget and ct<=1.25*bt),
        baseline_mean=float(b.mean()),candidate_mean=float(c.mean()),relative_improvement=float(1-c.mean()/b.mean()),
        baseline_seconds=bt,candidate_seconds=ct,runtime_ratio=ct/bt,cells=cells,verified_files=count,model_fits=6,
        scope='explored fabert TRAIN threefold CV; single-pass approximate LR, not full AMLB/API/generalization or hard-real-time guarantee')


def suite(stage):
    verify(stage);save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic();(stage/'cells').mkdir();e=os.environ.copy();e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=str(stage/'source'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:e[k]='8'
    for fold in range(3):
        for side in ['standard','quantile']:
            out=stage/'cells'/f'{side}-{fold}';out.mkdir()
            args=[sys.executable,str(stage/'deadline_quantile_probe.py'),'cell','--stage',str(stage),'--side',side,'--fold',str(fold)]
            with (out/'worker.log').open('x') as log:
                before=time.monotonic();p=subprocess.Popen(args,cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timed=False
                try:code=p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    timed=True;os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    code=p.returncode
            save(out/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed,seconds=time.monotonic()-before))
            assert code==0 and not timed
    r=audit(stage);r['stage_seconds']=time.monotonic()-start;assert r['stage_seconds']<=390
    save(stage/'independent-audit.json',r);save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cell','suite','audit']);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--side',choices=['standard','quantile']);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.mode=='cell':
        frame,y=data(a.stage);budget=CELL_BUDGET
        if a.side=='quantile':budget=paired_allowance(json.loads((a.stage/'cells'/f'standard-{a.fold}'/'result.json').read_text())['cell_seconds'])
        cell(frame,y,a.stage/'cells'/f'{a.side}-{a.fold}',a.side,a.fold,budget)
    elif a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:suite(a.stage)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
