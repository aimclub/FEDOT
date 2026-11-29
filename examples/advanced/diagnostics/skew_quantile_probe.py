"""H38: AutoGluon-inspired fit-local skew normalization for bounded linear CV.

Standalone TRAIN mechanism probe; not a FEDOT/AMLB end-to-end score.
Only the numeric representation differs; no parameter or threshold search.
"""
import argparse
import hashlib
import json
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    payload=json.dumps(value,indent=2,allow_nan=False)
    with path.open('x',encoding='utf8') as f:f.write(payload)


def verify(stage):
    m=json.loads((stage/'manifest.json').read_text())
    for name,digest in m['files'].items():assert sha(stage/name)==digest,name
    return len(m['files'])


class SkewRepresentation:
    """Numeric-only, target-free; bool/integer roles retain standard scaling.

    Float columns with >2 distinct observed values and |pandas skew|>.99
    receive normal quantiles. This explicit role rule is an adaptation, not
    an exact copy of AutoGluon's whole feature generator/metadata pipeline.
    """
    def __init__(self,enabled):self.enabled=enabled

    def fit(self,frame):
        if not frame.columns.is_unique or len(frame)<3 or not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
            raise ValueError('Need unique numeric columns and >=3 fit rows')
        self.columns=list(frame);self.dtypes=[str(t) for t in frame.dtypes]
        clean=frame.replace([np.inf,-np.inf],np.nan)
        self.medians=clean.median().fillna(0).to_numpy(dtype=float)
        self.skew=clean.skew().to_numpy(dtype=float)
        selected=[i for i,c in enumerate(frame) if pd.api.types.is_float_dtype(frame[c].dtype)
                  and clean[c].nunique()>2 and np.isfinite(self.skew[i]) and abs(self.skew[i])>.99]
        self.selected=selected if self.enabled else []
        x=self.impute(frame);self.scale=StandardScaler().fit(x)
        self.quantile=None
        if self.selected:
            self.quantile=QuantileTransformer(n_quantiles=min(1000,len(frame)),output_distribution='normal',
                subsample=10000,random_state=104769).fit(x[:,self.selected])
        return self

    def impute(self,frame):
        x=frame.to_numpy(dtype=float,copy=True);x[~np.isfinite(x)]=np.nan
        return np.where(np.isnan(x),self.medians,x)

    def transform(self,frame):
        if list(frame)!=self.columns or [str(t) for t in frame.dtypes]!=self.dtypes:
            raise ValueError('Feature schema mismatch')
        x=self.impute(frame);out=self.scale.transform(x)
        if self.selected:out[:,self.selected]=self.quantile.transform(x[:,self.selected])
        assert out.shape==frame.shape and np.isfinite(out).all()
        return out

    def arrays(self):
        return dict(medians=self.medians,skew=self.skew,mean=self.scale.mean_,scale=self.scale.scale_,
                    selected=np.asarray(self.selected,dtype=int),
                    quantiles=self.quantile.quantiles_ if self.quantile is not None else np.empty((0,0)),
                    references=self.quantile.references_ if self.quantile is not None else np.empty(0))


def data(stage,smoke=False):
    if smoke:
        rng=np.random.RandomState(104770);x=rng.normal(size=(120,7));x[:,0]=np.exp(x[:,0]*2)
        y=np.arange(120)%3;x[:,1]+=y
        return pd.DataFrame(x,columns=[f'x{i}' for i in range(7)]),y
    frame=pd.read_pickle(stage/'train-frame.pkl')
    with np.load(stage/'train.npz',allow_pickle=False) as z:y=z['target'].ravel()
    assert frame.shape==(7413,800) and len(y)==7413 and len(np.unique(y))==7
    return frame,y


def cell(frame,y,out,side,fold):
    train,valid=list(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))[fold]
    started=time.monotonic();rep=SkewRepresentation(side=='quantile').fit(frame.iloc[train])
    xtrain=rep.transform(frame.iloc[train]);xvalid=rep.transform(frame.iloc[valid]);prep_seconds=time.monotonic()-started
    params=dict(C=1.0,solver='lbfgs',max_iter=1000,tol=1e-4,n_jobs=8,random_state=104735)
    model=LogisticRegression(**params);before=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(xtrain,y[train])
    fit_seconds=time.monotonic()-before;pr=model.predict_proba(xvalid)
    arrays=rep.arrays();arrays.update(train_rows=train,valid_rows=valid,truth=y[valid],classes=model.classes_,
        probabilities=pr,coef=model.coef_,intercept=model.intercept_)
    with (out/'arrays.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    record=dict(side=side,fold=fold,columns=list(frame),dtypes=[str(t) for t in frame.dtypes],params=params,
        selected_columns=[frame.columns[i] for i in rep.selected],n_iter=model.n_iter_.tolist(),
        warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught],
        prep_seconds=prep_seconds,fit_seconds=fit_seconds,cell_seconds=time.monotonic()-started,
        model_fits=1,npz_sha256=sha(out/'arrays.npz'),
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']})
    save(out/'result.json',record)


def audit_cell(frame,y,out,side,fold):
    r=json.loads((out/'result.json').read_text());assert r['side']==side and r['fold']==fold
    assert r['npz_sha256']==sha(out/'arrays.npz') and r['model_fits']==1
    assert r['params']==dict(C=1.0,solver='lbfgs',max_iter=1000,tol=1e-4,n_jobs=8,random_state=104735)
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
    return dict(loss=loss,selected_features=len(selected),n_iter=r['n_iter'],converged=max(r['n_iter'])<1000,
                prep_seconds=r['prep_seconds'],fit_seconds=r['fit_seconds'],cell_seconds=r['cell_seconds'])


def audit(stage,smoke=False):
    count=verify(stage);frame,y=data(stage,smoke);cells={}
    for side in ['standard','quantile']:
        cells[side]=[]
        for fold in range(3):
            out=stage/'cells'/f'{side}-{fold}';p=json.loads((out/'process.json').read_text())
            assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=60
            saved=json.loads((out/'result.json').read_text())
            assert saved['environment']==dict(PYTHONPATH=str(stage/'source'),FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
            cells[side].append(audit_cell(frame,y,out,side,fold))
    b=np.asarray([r['loss'] for r in cells['standard']]);c=np.asarray([r['loss'] for r in cells['quantile']])
    converged=all(r['converged'] for rows in cells.values() for r in rows)
    active=all(r['selected_features']>0 for r in cells['quantile'])
    quality=bool(active and converged and c.mean()<=.99*b.mean() and np.all(c<=1.02*b))
    runtime_ratio=sum(r['cell_seconds'] for r in cells['quantile'])/sum(r['cell_seconds'] for r in cells['standard'])
    return dict(contract_passed=True,mechanism_active=active,all_converged=converged,quality_gate_passed=quality,
        efficiency_gate_passed=bool(quality and runtime_ratio<=1.25),runtime_ratio=runtime_ratio,
        baseline_mean=float(b.mean()),candidate_mean=float(c.mean()),relative_improvement=float(1-c.mean()/b.mean()),
        cells=cells,verified_files=count,model_fits=6,
        scope='explored fabert outer-TRAIN fold6, three inner folds; no outer scores/full AMLB/API/independent-generalization claim')


def suite(stage,smoke=False):
    verify(stage);save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic();(stage/'cells').mkdir();e=os.environ.copy();e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=str(stage/'source'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:e[k]='8'
    # Complete control and candidate regardless of observed quality; no adaptive stopping by scores.
    for side in ['standard','quantile']:
        for fold in range(3):
            out=stage/'cells'/f'{side}-{fold}';out.mkdir()
            args=[sys.executable,str(stage/'skew_quantile_probe.py'),'cell','--stage',str(stage),'--side',side,'--fold',str(fold)]
            if smoke:args.append('--smoke')
            with (out/'worker.log').open('x') as log:
                before=time.monotonic();p=subprocess.Popen(args,cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timed_out=False
                try:code=p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    code=p.returncode
            save(out/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-before))
            assert code==0 and not timed_out
    result=audit(stage,smoke);result['stage_seconds']=time.monotonic()-start;assert result['stage_seconds']<=390
    save(stage/'independent-audit.json',result);save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cell','suite','audit']);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--side',choices=['standard','quantile']);p.add_argument('--fold',type=int);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.mode=='cell':
        frame,y=data(a.stage,a.smoke);cell(frame,y,a.stage/'cells'/f'{a.side}-{a.fold}',a.side,a.fold)
    elif a.mode=='audit':print(json.dumps(audit(a.stage,a.smoke),indent=2))
    else:
        try:suite(a.stage,a.smoke)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
