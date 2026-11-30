"""H40: paid calibration and one warm-start continuation, no quality feedback.

Direct TRAIN-only probe. Time prediction is NOT a hard real-time guarantee:
actual measured overruns fail the gate, even when predictions remain valid.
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
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from examples.advanced.diagnostics.skew_quantile_probe import (
    SkewRepresentation, data, save, sha, verify)

# Equal per-fold allocation: the fixed H38 control sum times its original 1.25
# allowance, divided by three. Historical clock determines only the allowance;
# contemporary controls determine the H40 quality and relative-time gates.
CELL_BUDGET = 1.25 * 17.258687999099493 / 3
RESERVE = 1.0
PARAMS = dict(C=1.0, solver='lbfgs', max_iter=100, tol=1e-4,
              n_jobs=8, random_state=104735, warm_start=True)


def continuation(elapsed, calibration_seconds, used, converged, budget=CELL_BUDGET):
    if not all(math.isfinite(x) and x >= 0 for x in [elapsed, calibration_seconds, budget]):
        raise ValueError('Nonfinite or negative timing')
    if calibration_seconds <= 0 or not isinstance(used, int) or not 1 <= used <= 100:
        raise ValueError('Invalid paid calibration')
    if converged:
        return 0
    remaining = max(0., budget - RESERVE - elapsed)
    # 20% safety margin, no assumed speedup from a warm solver. No extra trials.
    return max(0, min(1000 - used, math.floor(.8 * remaining * used / calibration_seconds) - 1))


def cell(frame, y, out, side, fold):
    train, valid = list(StratifiedKFold(3, shuffle=True, random_state=42).split(frame, y))[fold]
    started = time.monotonic()
    rep = SkewRepresentation(side == 'quantile').fit(frame.iloc[train])
    xtrain = rep.transform(frame.iloc[train]); xvalid = rep.transform(frame.iloc[valid])
    prep_seconds = time.monotonic() - started
    if prep_seconds >= CELL_BUDGET - RESERVE:
        raise TimeoutError('No calibration budget after preprocessing')
    model = LogisticRegression(**PARAMS); stages = []
    def fit_once(limit):
        model.max_iter = limit
        before = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always'); model.fit(xtrain, y[train])
        stages.append(dict(limit=limit, used=int(max(model.n_iter_)), seconds=time.monotonic()-before,
                           warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught]))
    fit_once(100)
    calibration = stages[0]
    converged = calibration['used'] < 100 and not any(w['category']=='ConvergenceWarning' for w in calibration['warnings'])
    decision_elapsed = time.monotonic()-started
    extra = continuation(decision_elapsed, calibration['seconds'], calibration['used'], converged)
    if extra:
        fit_once(extra)
    pr = model.predict_proba(xvalid)
    arrays = rep.arrays()
    arrays.update(train_rows=train, valid_rows=valid, truth=y[valid], classes=model.classes_,
                  probabilities=pr, coef=model.coef_, intercept=model.intercept_)
    with (out/'arrays.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    record = dict(side=side, fold=fold, columns=list(frame), dtypes=[str(t) for t in frame.dtypes],
                  params=PARAMS, selected_columns=[frame.columns[i] for i in rep.selected],
                  n_iter=model.n_iter_.tolist(), stages=stages, decision_elapsed=decision_elapsed,
                  continuation_limit=extra, calibration_converged=converged,
                  budget=CELL_BUDGET, reserve=RESERVE, prep_seconds=prep_seconds,
                  fit_seconds=sum(s['seconds'] for s in stages), cell_seconds=time.monotonic()-started,
                  model_fits=len(stages), npz_sha256=sha(out/'arrays.npz'),
                  environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']})
    save(out/'result.json', record)


def audit_timing(r):
    assert r['params'] == PARAMS and r['budget'] == CELL_BUDGET and r['reserve'] == RESERVE
    assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['prep_seconds','fit_seconds','cell_seconds','decision_elapsed'])
    stages=r['stages']; assert len(stages) in [1,2] and r['model_fits']==len(stages)
    first=stages[0]; assert first['limit']==100
    for s in stages:
        assert isinstance(s['used'],int) and 1<=s['used']<=s['limit']<=1000
        assert math.isfinite(s['seconds']) and s['seconds']>0
    conv=first['used']<100 and not any(w['category']=='ConvergenceWarning' for w in first['warnings'])
    assert r['calibration_converged']==conv
    # Independently repeat admission arithmetic instead of calling continuation.
    remaining=max(0., CELL_BUDGET-RESERVE-r['decision_elapsed'])
    expected=0 if conv else max(0,min(1000-first['used'],math.floor(.8*remaining*first['used']/first['seconds'])-1))
    assert r['continuation_limit']==expected and len(stages)==(2 if expected else 1)
    if expected: assert stages[1]['limit']==expected
    assert r['n_iter']==[stages[-1]['used']]
    assert r['fit_seconds']==sum(s['seconds'] for s in stages)
    assert r['decision_elapsed']>=r['prep_seconds']+first['seconds']
    assert r['cell_seconds']>=r['prep_seconds']+r['fit_seconds']
    assert sum(s['used'] for s in stages)<=1000
    return dict(budget_passed=r['cell_seconds']<=CELL_BUDGET, stages=stages,
                total_iterations=sum(s['used'] for s in stages),
                converged=stages[-1]['used']<stages[-1]['limit'] and not any(w['category']=='ConvergenceWarning' for w in stages[-1]['warnings']))


# Independent feature/statistic/softmax reconstruction below is copied from the
# frozen H38 auditor; only optimizer metadata and convergence semantics differ.
def audit_cell(frame,y,out,side,fold):
    r=json.loads((out/'result.json').read_text());assert r['side']==side and r['fold']==fold
    assert r['npz_sha256']==sha(out/'arrays.npz'); timing=audit_timing(r)
    assert r['columns']==list(frame) and r['dtypes']==[str(t) for t in frame.dtypes]
    assert r['cell_seconds']<=45
    train,valid=list(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))[fold]
    with np.load(out/'arrays.npz',allow_pickle=False) as z:
        assert np.array_equal(train,z['train_rows']) and np.array_equal(valid,z['valid_rows'])
        assert np.array_equal(y[valid],z['truth']) and np.array_equal(np.unique(y),z['classes'])
        raw=frame.iloc[train].replace([np.inf,-np.inf],np.nan)
        # Independently rederive each feature statistic using only fit rows.
        medians=np.asarray([raw[c].median() if raw[c].notna().any() else 0 for c in frame])
        assert np.array_equal(medians,z['medians'])
        skew=np.asarray([raw[c].skew() for c in frame]);assert np.allclose(skew,z['skew'],rtol=1e-12,atol=1e-12,equal_nan=True)
        selected=[i for i,c in enumerate(frame) if pd.api.types.is_float_dtype(frame[c].dtype)
                  and raw[c].nunique()>2 and np.isfinite(skew[i]) and abs(skew[i])>.99] if side=='quantile' else []
        assert selected==z['selected'].tolist() and r['selected_columns']==[frame.columns[i] for i in selected]
        xfit=raw.to_numpy(dtype=float);xfit=np.where(np.isnan(xfit),medians,xfit)
        assert np.allclose(xfit.mean(axis=0),z['mean'],rtol=1e-10,atol=1e-10)
        sd=xfit.std(axis=0);sd[sd==0]=1
        assert np.allclose(sd,z['scale'],rtol=1e-10,atol=1e-10)
        x=frame.iloc[valid].to_numpy(dtype=float);x[~np.isfinite(x)]=np.nan;x=np.where(np.isnan(x),medians,x)
        transformed=(x-z['mean'])/z['scale']
        if selected:
            expected=np.nanpercentile(xfit[:,selected],np.linspace(0,100,min(1000,len(train))),axis=0)
            assert np.allclose(expected,z['quantiles'],rtol=1e-10,atol=1e-10)
            qt=QuantileTransformer(output_distribution='normal');qt.quantiles_=z['quantiles'];qt.references_=z['references']
            qt.n_quantiles_=len(z['references']);qt.n_features_in_=len(selected)
            transformed[:,selected]=qt.transform(x[:,selected])  # transform only; no refit/predict
        pr=z['probabilities'];assert pr.shape==(len(valid),len(np.unique(y))) and np.isfinite(pr).all()
        assert (pr>=0).all() and (pr<=1).all() and np.allclose(pr.sum(axis=1),1,rtol=0,atol=1e-10)
        reconstructed=softmax(transformed@z['coef'].T+z['intercept'],axis=1)
        assert np.allclose(pr,reconstructed,rtol=0,atol=1e-10)
        index=np.searchsorted(z['classes'],y[valid]);loss=float(-np.log(np.clip(pr[np.arange(len(valid)),index],np.finfo(float).eps,1)).mean())
    return dict(loss=loss,selected_features=len(selected),n_iter=r['n_iter'],**timing,
                prep_seconds=r['prep_seconds'],fit_seconds=r['fit_seconds'],cell_seconds=r['cell_seconds'])




def audit(stage):
    count=verify(stage); frame,y=data(stage); cells={}
    for side in ['standard','quantile']:
        cells[side]=[]
        for fold in range(3):
            out=stage/'cells'/f'{side}-{fold}'
            p=json.loads((out/'process.json').read_text())
            assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=60
            r=json.loads((out/'result.json').read_text())
            assert r['environment']==dict(PYTHONPATH=str(stage/'source'),FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
            cells[side].append(audit_cell(frame,y,out,side,fold))
    b=np.asarray([r['loss'] for r in cells['standard']]); c=np.asarray([r['loss'] for r in cells['quantile']])
    bt=sum(r['cell_seconds'] for r in cells['standard']); ct=sum(r['cell_seconds'] for r in cells['quantile'])
    active=all(r['selected_features']>0 for r in cells['quantile'])
    quality=bool(active and c.mean()<=.99*b.mean() and np.all(c<=1.02*b))
    budget=all(r['budget_passed'] for rows in cells.values() for r in rows)
    return dict(contract_passed=True,quality_gate_passed=quality,budget_gate_passed=budget,
                efficiency_gate_passed=bool(quality and budget and ct<=1.25*bt),
                baseline_mean=float(b.mean()),candidate_mean=float(c.mean()),relative_improvement=float(1-c.mean()/b.mean()),
                baseline_seconds=bt,candidate_seconds=ct,runtime_ratio=ct/bt,cell_budget=CELL_BUDGET,
                all_converged=all(r['converged'] for rows in cells.values() for r in rows),
                cells=cells,verified_files=count,model_fits=sum(len(r['stages']) for rows in cells.values() for r in rows),
                scope='explored fabert outer-TRAIN fold6 inner CV; intentionally bounded approximate fits, no full AMLB/API/generalization or hard-real-time guarantee')


def suite(stage):
    verify(stage); save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic(); (stage/'cells').mkdir(); e=os.environ.copy(); e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=str(stage/'source'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: e[k]='8'
    # Interleave mandatory controls; no decision depends on validation loss.
    for fold in range(3):
        for side in ['standard','quantile']:
            out=stage/'cells'/f'{side}-{fold}'; out.mkdir()
            args=[sys.executable,str(stage/'budgeted_quantile_probe.py'),'cell','--stage',str(stage),'--side',side,'--fold',str(fold)]
            with (out/'worker.log').open('x') as log:
                before=time.monotonic(); p=subprocess.Popen(args,cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); timed_out=False
                try: code=p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    timed_out=True; os.killpg(p.pid,signal.SIGTERM)
                    try: p.wait(timeout=5)
                    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
                    code=p.returncode
            save(out/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-before))
            assert code==0 and not timed_out
    result=audit(stage); result['stage_seconds']=time.monotonic()-start; assert result['stage_seconds']<=390
    save(stage/'independent-audit.json',result); save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['cell','suite','audit']); p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--side',choices=['standard','quantile']); p.add_argument('--fold',type=int); a=p.parse_args()
    if a.mode=='cell':
        frame,y=data(a.stage); cell(frame,y,a.stage/'cells'/f'{a.side}-{a.fold}',a.side,a.fold)
    elif a.mode=='audit': print(json.dumps(audit(a.stage),indent=2))
    else:
        try: suite(a.stage)
        except BaseException as error: save(a.stage/'FAILED',dict(error=repr(error))); raise
