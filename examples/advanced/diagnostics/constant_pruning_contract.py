"""H37: LightAutoML-inspired strictly constant TRAIN feature removal, direct LGBM.

Independent implementation; stricter than LightAutoML's .999 frequency threshold.
Learner correctness probe, not FEDOT API integration, tuning or generalization.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)


def verify(stage):
    m=json.loads((stage/'manifest.json').read_text())
    for name,digest in m['files'].items():assert sha(stage/name)==digest,name
    return len(m['files'])


def constant_columns(train):
    """Features only; missing is a value, so constant plus missing is retained."""
    if len(train)==0 or not train.columns.is_unique:raise ValueError('Invalid TRAIN frame')
    drop=[c for c in train if train[c].nunique(dropna=False)==1]
    if len(drop)==len(train.columns):raise ValueError('Would remove every feature')
    return drop


def experiment(frame,y,out,smoke=False):
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import log_loss
    train,valid=next(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))
    # The mapping is learned ONLY from this fit partition, never validation rows.
    drop=constant_columns(frame.iloc[train]);keep=[c for c in frame if c not in drop]
    records={}; arrays=dict(train_rows=train,valid_rows=valid,truth=y[valid],classes=np.unique(y))
    params=dict(n_estimators=4 if smoke else 100,n_jobs=8,random_state=104735,verbosity=-1,
                min_child_weight=1.0)  # existing FEDOT multiclass safeguard, explicit on both
    for side,columns in [('baseline',list(frame)),('pruned',keep)]:
        start=time.monotonic();observed=[]
        def time_limit(env):
            if time.monotonic()-start>21.6:raise TimeoutError('Per-fit 21.6s exceeded')
            observed.append(env.iteration)
        model=LGBMClassifier(**params)
        model.fit(frame.iloc[train].loc[:,columns],y[train],callbacks=[time_limit])
        seconds=time.monotonic()-start;assert seconds<=21.6
        pr=model.predict_proba(frame.iloc[valid].loc[:,columns]);arrays[side]=pr
        model.booster_.save_model(str(out/(side+'-model.txt')))
        records[side]=dict(columns=columns,fit_seconds=seconds,iterations=model.booster_.current_iteration(),
            trees=model.booster_.num_trees(),model_params=model.get_params(),classes=model.classes_.tolist(),
            feature_names=model.booster_.feature_name(),callbacks=1,callback_iterations=observed,
            loss=float(log_loss(y[valid],pr,labels=model.classes_)),fit_rows=len(train))
    with (out/'probabilities.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    save(out/'result.json',dict(smoke=smoke,dropped=drop,cells=records,model_fits=2,
        max_probability_delta=float(np.max(np.abs(arrays['baseline']-arrays['pruned']))),
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']}))


def audit_output(frame,y,out,smoke=False):
    from lightgbm import Booster
    from sklearn.model_selection import StratifiedKFold
    r=json.loads((out/'result.json').read_text());assert r['smoke']==smoke and r['model_fits']==2
    train,valid=next(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))
    # Independent scalar equality, not the implementation's nunique.
    dropped=[]
    for c in frame:
        values=frame.iloc[train][c].tolist();first=values[0]
        if all((pd.isna(v) and pd.isna(first)) or v==first for v in values):dropped.append(c)
    assert r['dropped']==dropped
    with np.load(out/'probabilities.npz',allow_pickle=False) as z:
        assert np.array_equal(z['train_rows'],train) and np.array_equal(z['valid_rows'],valid)
        assert np.array_equal(z['truth'],y[valid]) and np.array_equal(z['classes'],np.unique(y))
        losses={}
        for side in ['baseline','pruned']:
            c=r['cells'][side];columns=list(frame) if side=='baseline' else [x for x in frame if x not in dropped]
            assert c['columns']==columns and c['feature_names']==columns and c['fit_rows']==len(train)
            assert c['fit_seconds']<=21.6 and c['callbacks']==1 and c['model_params']['n_jobs']==8
            assert c['model_params']['n_estimators']==(4 if smoke else 100)
            b=Booster(model_file=str(out/(side+'-model.txt')))
            assert b.num_feature()==len(columns) and b.current_iteration()==c['iterations'] and b.num_trees()==c['trees']
            assert 0<c['iterations']<=(4 if smoke else 100)
            assert c['callback_iterations']==list(range(4 if smoke else 100))
            pr=z[side];assert pr.shape==(len(valid),len(np.unique(y))) and np.isfinite(pr).all()
            assert (pr>=0).all() and (pr<=1).all() and np.allclose(pr.sum(axis=1),1,rtol=0,atol=1e-10)
            lookup={v:i for i,v in enumerate(z['classes'])};indices=np.array([lookup[v] for v in y[valid]])
            loss=float(-np.log(np.clip(pr[np.arange(len(valid)),indices],np.finfo(float).eps,1)).mean())
            assert abs(loss-c['loss'])<1e-10;losses[side]=loss
        delta=float(np.max(np.abs(z['baseline']-z['pruned'])))
        assert delta==r['max_probability_delta']
    assert r['cells']['baseline']['model_params']==r['cells']['pruned']['model_params']
    return dict(correctness_audit_passed=True,probability_preservation_passed=delta<=1e-12,
                dropped=dropped,input_columns=len(frame.columns),retained_columns=len(frame.columns)-len(dropped),
                train_rows=len(train),validation_rows=len(valid),losses=losses,max_probability_delta=delta,
                fit_seconds={k:v['fit_seconds'] for k,v in r['cells'].items()},model_fits=2,
                scope='first split42 TRAIN partition, direct fixed LightGBM, no HPO/API/fullpair/outer/generalization/speed claim')


def load(stage):
    frame=pd.read_pickle(stage/'train-frame.pkl')
    with np.load(stage/'train.npz',allow_pickle=False) as z:y=z['target'].ravel()
    assert frame.shape==(7413,800) and len(y)==7413
    return frame,y


def audit(stage):
    n=verify(stage);frame,y=load(stage);result=audit_output(frame,y,stage/'pair')
    result['verified_files']=n
    return result


def run(stage):
    verify(stage);save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic();frame,y=load(stage);out=stage/'pair';out.mkdir()
    experiment(frame,y,out);result=audit(stage);result['stage_seconds']=time.monotonic()-start
    assert result['stage_seconds']<=90
    save(stage/'independent-audit.json',result)
    save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','audit']);p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    if a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:run(a.stage)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
