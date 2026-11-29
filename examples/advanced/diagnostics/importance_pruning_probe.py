"""H39: zero-gain feature filtering inspired by LightAutoML, bounded ABBA probe.

Selection uses a hash-bound retained fit-partition model; no validation target
enters selection. Charge selector cost in the prospective repeated-fit workload.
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

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from examples.advanced.diagnostics.constant_pruning_contract import sha,save,verify

ORDER=['a0','b0','b1','a1']


def keep_positive(names,importance):
    values=np.asarray(importance)
    if len(names)!=len(values) or len(set(names))!=len(names) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Invalid gain importance/schema')
    kept=[c for c,v in zip(names,values) if v>0]
    if not kept:raise ValueError('No positive-gain features; do not invent a fallback')
    return kept


def select(stage,columns):
    from lightgbm import Booster
    model=Booster(model_file=str(stage/'selector-model.txt'));assert model.feature_name()==columns
    return keep_positive(columns,model.feature_importance('gain'))


def load(stage):
    frame=pd.read_pickle(stage/'train-frame.pkl')
    with np.load(stage/'train.npz',allow_pickle=False) as z:y=z['target'].ravel()
    train,valid=next(StratifiedKFold(3,shuffle=True,random_state=42).split(frame,y))
    with np.load(stage/'selector-probabilities.npz',allow_pickle=False) as z:
        assert np.array_equal(z['train_rows'],train) and np.array_equal(z['valid_rows'],valid)
        assert np.array_equal(z['truth'],y[valid])
    return frame,y,train,valid


def fit_one(frame,y,train,valid,columns,out,params):
    from lightgbm import LGBMClassifier
    before=time.monotonic();x=frame.iloc[train].loc[:,columns];v=frame.iloc[valid].loc[:,columns]
    prep_seconds=time.monotonic()-before;start=time.monotonic();iterations=[]
    def limit(env):
        if time.monotonic()-start>21.6:raise TimeoutError('21.6s per-fit budget exceeded')
        iterations.append(env.iteration)
    model=LGBMClassifier(**params);model.fit(x,y[train],callbacks=[limit]);fit_seconds=time.monotonic()-start
    assert fit_seconds<=21.6
    begin_predict=time.monotonic();pr=model.predict_proba(v);predict_seconds=time.monotonic()-begin_predict
    model.booster_.save_model(str(out/'model.txt'))
    with (out/'arrays.npz').open('xb') as f:np.savez_compressed(f,probs=pr,truth=y[valid],classes=model.classes_,train_rows=train,valid_rows=valid)
    save(out/'result.json',dict(columns=columns,params=model.get_params(),fit_seconds=fit_seconds,
        prep_seconds=prep_seconds,predict_seconds=predict_seconds,work_seconds=prep_seconds+fit_seconds+predict_seconds,
        iterations=model.booster_.current_iteration(),trees=model.booster_.num_trees(),callback_iterations=iterations,
        model_fits=1,arrays_sha=sha(out/'arrays.npz')))


def cell(stage,name):
    frame,y,train,valid=load(stage);before=time.monotonic();kept=select(stage,list(frame));selection_seconds=time.monotonic()-before
    parent=json.loads((stage/'selector-result.json').read_text());params=parent['cells']['baseline']['model_params']
    out=stage/'cells'/name;columns=kept if name.startswith('b') else list(frame)
    fit_one(frame,y,train,valid,columns,out,params)
    save(out/'selection.json',dict(seconds=selection_seconds,kept=kept))


def audit(stage):
    from lightgbm import Booster
    count=verify(stage);frame,y,train,valid=load(stage)
    old=json.loads((stage/'selector-result.json').read_text());proof=json.loads((stage/'selector-semantic-audit.json').read_text())
    assert sha(stage/'selector-model.txt')==proof['baseline_model_sha']
    selector=Booster(model_file=str(stage/'selector-model.txt'));gain={c:0. for c in frame}
    def visit(node):
        if 'split_feature' in node:
            gain[selector.feature_name()[node['split_feature']]]+=node['split_gain']
            visit(node['left_child']);visit(node['right_child'])
    for tree in selector.dump_model()['tree_info']:visit(tree['tree_structure'])
    kept=[c for c in frame if gain[c]>0];assert len(kept)==661
    assert set(kept).issubset(frame) and len(frame.columns)==800
    cells={};arrays={}
    for name in ORDER:
        out=stage/'cells'/name;r=json.loads((out/'result.json').read_text());p=json.loads((out/'process.json').read_text())
        selection=json.loads((out/'selection.json').read_text());assert selection['kept']==kept
        assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=40
        assert r['model_fits']==1 and r['params']==old['cells']['baseline']['model_params']
        assert r['columns']==(kept if name.startswith('b') else list(frame))
        assert r['fit_seconds']<=21.6 and r['callback_iterations']==list(range(100))
        assert all(np.isfinite(r[k]) and r[k]>=0 for k in ['fit_seconds','prep_seconds','predict_seconds','work_seconds'])
        assert r['work_seconds']==r['fit_seconds']+r['prep_seconds']+r['predict_seconds']
        model=Booster(model_file=str(out/'model.txt'))
        assert model.current_iteration()==r['iterations']==100 and model.num_trees()==r['trees']==700
        assert model.feature_name()==r['columns'] and model.num_feature()==len(r['columns'])
        assert r['arrays_sha']==sha(out/'arrays.npz')
        with np.load(out/'arrays.npz',allow_pickle=False) as z:
            assert np.array_equal(z['train_rows'],train) and np.array_equal(z['valid_rows'],valid)
            assert np.array_equal(z['truth'],y[valid]) and np.array_equal(z['classes'],np.unique(y))
            pr=z['probs'];assert pr.shape==(2471,7) and np.isfinite(pr).all() and (pr>=0).all() and (pr<=1).all()
            assert np.allclose(pr.sum(axis=1),1,rtol=0,atol=1e-10)
            loss=float(-np.log(np.clip(pr[np.arange(len(valid)),np.searchsorted(z['classes'],y[valid])],np.finfo(float).eps,1)).mean())
            arrays[name]=pr.copy()
        cells[name]=dict(loss=loss,work_seconds=r['work_seconds'],fit_seconds=r['fit_seconds'],
            prep_seconds=r['prep_seconds'],predict_seconds=r['predict_seconds'],process_seconds=p['seconds'],selection_seconds=selection['seconds'])
    assert np.array_equal(arrays['a0'],arrays['a1']) and np.array_equal(arrays['b0'],arrays['b1'])
    with np.load(stage/'selector-probabilities.npz') as z:assert np.array_equal(z['baseline'],arrays['a0'])
    a=float(np.median([cells[n]['work_seconds'] for n in ['a0','a1']]))
    b=float(np.median([cells[n]['work_seconds'] for n in ['b0','b1']]))
    # Charge a contemporary full-width fit, not a free historical selector.
    selector_charge=max(cells[n]['work_seconds'] for n in ['a0','a1'])+max(c['selection_seconds'] for c in cells.values())
    projected_control=5*a;projected_candidate=selector_charge+5*b
    quality=cells['b0']['loss']<=1.01*cells['a0']['loss']
    return dict(contract_passed=True,quality_guard_passed=quality,
        efficiency_gate_passed=bool(quality and b<=.9*a and projected_candidate<=projected_control),
        baseline_median_work_seconds=a,candidate_median_work_seconds=b,work_ratio=b/a,
        charged_selector_seconds=selector_charge,five_fit_control_seconds=projected_control,
        five_fit_candidate_seconds=projected_candidate,break_even_downstream_fits=math.ceil(selector_charge/(a-b)) if a>b else None,
        input_columns=800,retained_columns=len(kept),dropped_columns=139,
        max_probability_delta=float(np.max(np.abs(arrays['a0']-arrays['b0']))),cells=cells,
        verified_files=count,model_fits=4,new_selector_fits=0,
        scope='explored fabert TRAIN split42, model-based zero-gain filter; ABBA timings and five-fit projection, not full AMLB or statistical speed proof')


def suite(stage):
    verify(stage);save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic();(stage/'cells').mkdir();e=os.environ.copy();e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=str(stage/'source'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:e[k]='8'
    for name in ORDER:
        out=stage/'cells'/name;out.mkdir()
        with (out/'worker.log').open('x') as log:
            before=time.monotonic();p=subprocess.Popen([sys.executable,str(stage/'importance_pruning_probe.py'),'cell','--stage',str(stage),'--name',name],cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timed_out=False
            try:code=p.wait(timeout=40)
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                code=p.returncode
        save(out/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed_out,seconds=time.monotonic()-before));assert code==0 and not timed_out
    result=audit(stage);result['stage_seconds']=time.monotonic()-start;assert result['stage_seconds']<=180
    save(stage/'independent-audit.json',result);save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['suite','cell','audit']);p.add_argument('--stage',type=Path,required=True);p.add_argument('--name',choices=ORDER);a=p.parse_args()
    if a.mode=='cell':cell(a.stage,a.name)
    elif a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:suite(a.stage)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
