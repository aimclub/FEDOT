"""H35: AutoGluon-inspired learned-round full-row refit, isolated diagnostic."""
import argparse
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time
from unittest.mock import patch
import numpy as np
from examples.advanced.diagnostics.cache_startup_contract import save,verify


def compress_rounds(tree_counts,classes,ceiling):
    if type(classes) is not int or classes!=3 or type(ceiling) is not int or ceiling<1:
        raise ValueError('This contract supports three-class GBDT only')
    if len(tree_counts)!=3 or any(type(x) is not int or x<=0 or x%classes or x//classes>ceiling for x in tree_counts):
        raise ValueError('Need three complete finite-horizon model counts')
    rounds=[x//classes for x in tree_counts]
    return rounds,round(mean(rounds))


def refit_spec(result):
    # H34 records18 CV models followed by one full refit; confirmation is15..17.
    if len(result['lgb_fits'])!=19:raise ValueError('Incomplete model lineage')
    graph=deepcopy(result['final_graph']);params=graph[0]['params']
    if graph[0]['operation']!='lgbm' or params['use_eval_set'] is not True:
        raise ValueError('Unexpected selected graph')
    counts=[]
    for f in result['lgb_fits'][15:18]:
        p=f['params']
        for k,v in params.items():
            if k not in ['use_eval_set','enable_categorical'] and p.get(k)!=v:raise ValueError('Model does not belong to selected graph')
        if p['n_estimators']!=100:raise ValueError('Unexpected original ceiling')
        counts.append(f['trees'])
    rounds,horizon=compress_rounds(counts,3,100)
    params.update(n_estimators=horizon,use_eval_set=False)
    return graph,dict(tree_counts=counts,retained_rounds=rounds,refit_rounds=horizon,aggregation='round(arithmetic_mean)',original_ceiling=100)


def worker(stage,output,smoke=False):
    import pandas as pd
    from lightgbm import LGBMClassifier
    from examples.advanced.diagnostics.budgeted_lgbm_probe import synthetic
    from examples.advanced.diagnostics.leaf_capacity_probe import capture_data
    from examples.advanced.diagnostics.fallback_rng_contract import graph_from_record
    from examples.advanced.diagnostics.calibrated_tuner_probe import graph_record
    if smoke:
        x=np.random.RandomState(104767).normal(size=(30,6)).astype('float32');y=np.arange(30)%3
        frame=pd.DataFrame(x,columns=[f'x{i}' for i in range(6)])
        graph=json.loads((stage/'h34-result.json').read_text())['initial_graph']
        graph[0]['params'].update(n_estimators=4,use_eval_set=False)
        policy=dict(tree_counts=[9,12,15],retained_rounds=[3,4,5],refit_rounds=4,aggregation='round(arithmetic_mean)',original_ceiling=100)
    else:
        frame=pd.read_parquet(stage/'train-frame.pd');y=np.load(stage/'train-target.npy').ravel()
        x,labels=synthetic();assert np.array_equal(frame.to_numpy(),x) and np.array_equal(y,labels)
        graph,policy=refit_spec(json.loads((stage/'h34-result.json').read_text()))
    data=capture_data(stage,frame,y);pipe=graph_from_record(graph);calls=[];original=LGBMClassifier.fit
    def observe(model,*args,**kwargs):
        x=kwargs.get('X',args[0] if args else None);target=kwargs.get('y',args[1] if len(args)>1 else None)
        r=dict(rows=len(x),target=np.asarray(target).ravel().tolist(),params=model.get_params(),eval_absent=kwargs.get('eval_set') is None,
               callbacks=[type(c).__name__ for c in kwargs.get('callbacks',[])])
        fitted=original(model,*args,**kwargs);r.update(iterations=model.booster_.current_iteration(),trees=model.booster_.num_trees())
        model.booster_.save_model(str(output/'model.txt'));calls.append(r);return fitted
    before=time.monotonic()
    with patch.object(LGBMClassifier,'fit',observe):pipe.fit(data,time_constraint=timedelta(seconds=21.6),n_jobs=8)
    seconds=time.monotonic()-before
    probs=pipe.predict(data,output_mode='full_probs').predict
    with (output/'train-predictions.npz').open('xb') as f:np.savez_compressed(f,probs=probs,truth=y,rows=np.asarray(data.idx))
    save(output/'result.json',dict(smoke=smoke,policy=policy,graph=graph_record(pipe),expected_graph=graph,calls=calls,fit_seconds=seconds,
        environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']}))


def audit_output(out,smoke=False):
    from lightgbm import Booster
    r=json.loads((out/'result.json').read_text());assert r['smoke']==smoke and r['fit_seconds']<=21.6
    assert r['graph']==r['expected_graph'] and len(r['calls'])==1
    p=r['policy'];rounds,horizon=compress_rounds(p['tree_counts'],3,100)
    assert p['retained_rounds']==rounds and p['refit_rounds']==horizon
    c=r['calls'][0];assert c['rows']==(30 if smoke else 90) and c['eval_absent']
    assert c['callbacks']==['_LightGBMFitTimeLimitCallback']
    assert c['params']['n_estimators']==horizon and c['params']['early_stopping_rounds'] is None and c['params']['n_jobs']==8
    for key,value in r['graph'][0]['params'].items():
        if key not in ['enable_categorical','use_eval_set','early_stopping_rounds']:assert c['params'][key]==value
    restored=Booster(model_file=str(out/'model.txt'))
    assert restored.current_iteration()==c['iterations'] and restored.num_trees()==c['trees']
    assert restored.num_model_per_iteration()==3 and 0<c['iterations']<=horizon
    if not smoke:assert c['iterations']==horizon and c['trees']==3*horizon
    with np.load(out/'train-predictions.npz',allow_pickle=False) as z:
        y=z['truth'];pr=z['probs'];assert np.array_equal(y,np.arange(len(y))%3) and c['target']==y.tolist()
        assert np.array_equal(z['rows'],np.arange(len(y))) and pr.shape==(len(y),3)
        assert np.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all() and np.allclose(pr.sum(axis=1),1,rtol=0,atol=1e-6)
    return dict(policy=p,rows=c['rows'],iterations=c['iterations'],trees=c['trees'],fit_seconds=r['fit_seconds'])


def audit(stage):
    n=verify(stage);p=json.loads((stage/'process.json').read_text());assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=60
    r=json.loads((stage/'candidate/result.json').read_text());expected,policy=refit_spec(json.loads((stage/'h34-result.json').read_text()))
    assert r['expected_graph']==expected and r['policy']==policy
    assert r['environment']==dict(PYTHONPATH=f'{stage}/vendor:{stage}/source:{stage}/harness',FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
    previous=json.loads((stage/'h34-audit.json').read_text());assert previous['quality_gate_passed'] and previous['cell']['final_graph']==json.loads((stage/'h34-result.json').read_text())['final_graph']
    detail=audit_output(stage/'candidate')
    return dict(contract_passed=True,verified_files=n,new_model_fits=1,detail=detail,process_seconds=p['seconds'],
                quality_tested=False,scope='AutoGluon-style round(mean) of three retained CV horizons; full TRAIN refit consumes every row; no test/outer scoring, generalization, speed or default promotion claim')


def suite(stage):
    from examples.advanced.diagnostics.run_followup import check_idle
    check_idle();verify(stage);save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    before=time.monotonic();(stage/'candidate').mkdir();e=os.environ.copy();e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=f'{stage}/vendor:{stage}/source:{stage}/harness',AMLB_PATH=str(stage/'harness'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:e[k]='8'
    with (stage/'worker.log').open('x') as log:
        start=time.monotonic();p=subprocess.Popen([sys.executable,str(stage/'learned_round_refit.py'),'worker','--stage',str(stage)],cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timed_out=False
        try:code=p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            code=p.returncode
    save(stage/'process.json',dict(exit_code=code,timed_out=timed_out,seconds=time.monotonic()-start));assert code==0 and not timed_out
    report=audit(stage);report['stage_seconds']=time.monotonic()-before;assert report['stage_seconds']<=90
    save(stage/'independent-audit.json',report);save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['suite','worker','audit']);p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    if a.mode=='worker':worker(a.stage,a.stage/'candidate')
    elif a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:suite(a.stage)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
