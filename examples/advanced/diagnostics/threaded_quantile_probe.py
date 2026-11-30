"""H42: avoid a fresh process for a single multinomial optimization task.

Three-arm bridge: original process standard, thread standard, thread quantile.
Only the latter two use the experimental scoped backend. No runtime defaults.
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

from joblib import parallel_backend
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from examples.advanced.diagnostics import deadline_quantile_probe as base

ARMS=['process-standard','thread-standard','thread-quantile']


def representation(arm):
    assert arm in ARMS
    return 'quantile' if arm=='thread-quantile' else 'standard'


def cell(frame,y,out,arm,fold,budget):
    started=time.monotonic();mode='threading' if arm.startswith('thread-') else 'loky'
    # One multinomial task, not eight simultaneous model fits. BLAS/OpenMP stay8.
    with threadpool_limits(limits=8), parallel_backend(mode,n_jobs=8):
        before_call=time.monotonic()-started
        inner_budget=budget-before_call
        base.cell(frame,y,out,representation(arm),fold,inner_budget)
        pools=[dict(api=p['internal_api'],threads=p['num_threads']) for p in threadpool_info()]
    base.save(out/'execution.json',dict(arm=arm,pid=os.getpid(),backend=mode,pools=pools,
        budget=budget,before_call_seconds=before_call,inner_budget=inner_budget,work_seconds=time.monotonic()-started))


def audit_cell(frame,y,out,arm,fold,budget):
    e=json.loads((out/'execution.json').read_text())
    assert e['arm']==arm and e['budget']==budget
    assert e['backend']==('threading' if arm.startswith('thread-') else 'loky')
    assert math.isfinite(e['before_call_seconds']) and e['before_call_seconds']>=0
    assert e['inner_budget']==budget-e['before_call_seconds']
    assert e['pools'] and all(p['threads']==8 for p in e['pools'])
    r=base.audit_cell(frame,y,out,representation(arm),fold,e['inner_budget'])
    assert (r['optimizer_pid']==e['pid'])==arm.startswith('thread-')
    assert math.isfinite(e['work_seconds']) and e['work_seconds']>=r['cell_seconds']+e['before_call_seconds']
    r.update(work_seconds=e['work_seconds'],budget=budget,budget_passed=e['work_seconds']<=budget,
             backend=e['backend'],cell_pid=e['pid'])
    return r


def audit(stage):
    count=base.verify(stage);frame,y=base.data(stage);cells={arm:[] for arm in ARMS}
    for fold in range(3):
        for arm in ARMS:
            out=stage/'cells'/f'{arm}-{fold}';p=json.loads((out/'process.json').read_text())
            assert p['exit_code']==0 and not p['timed_out'] and p['seconds']<=60
            r=json.loads((out/'result.json').read_text())
            assert r['environment']==dict(PYTHONPATH=str(stage/'source'),FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
            budget=base.CELL_BUDGET if arm!='thread-quantile' else min(base.CELL_BUDGET,1.25*cells[ARMS[0]][fold]['work_seconds'])
            cells[arm].append(audit_cell(frame,y,out,arm,fold,budget))
        with np.load(stage/'cells'/f'process-standard-{fold}'/'arrays.npz') as a,np.load(stage/'cells'/f'thread-standard-{fold}'/'arrays.npz') as b:
            assert np.array_equal(a['probabilities'],b['probabilities'])
            assert np.array_equal(a['coef'],b['coef']) and np.array_equal(a['intercept'],b['intercept'])
    means={a:float(np.mean([r['loss'] for r in cells[a]])) for a in ARMS}
    seconds={a:sum(r['work_seconds'] for r in cells[a]) for a in ARMS}
    b=np.asarray([r['loss'] for r in cells[ARMS[0]]]);c=np.asarray([r['loss'] for r in cells[ARMS[2]]])
    quality=bool(c.mean()<=.99*b.mean() and np.all(c<=1.02*b))
    budget=all(r['budget_passed'] for rows in cells.values() for r in rows)
    active=all(r['selected_features']>0 for r in cells[ARMS[2]])
    stopped=any(r['budget_stopped'] for r in cells[ARMS[2]])
    return dict(contract_passed=True,thread_control_exact=True,quality_gate_passed=quality,budget_gate_passed=budget,
        efficiency_gate_passed=bool(active and stopped and quality and budget and seconds[ARMS[2]]<=1.25*seconds[ARMS[0]]),
        mean_losses=means,work_seconds=seconds,combined_runtime_ratio=seconds[ARMS[2]]/seconds[ARMS[0]],
        quantile_vs_same_backend_ratio=seconds[ARMS[2]]/seconds[ARMS[1]],
        relative_improvement=float(1-c.mean()/b.mean()),clock_stop_active=stopped,
        cells=cells,verified_files=count,model_fits=9,
        scope='explored fabert TRAIN inner CV; combined dispatcher+quantile change vs process baseline, separate same-backend control; not full AMLB or hard realtime')


def suite(stage):
    base.verify(stage);base.save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start=time.monotonic();(stage/'cells').mkdir();e=os.environ.copy();e.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
    e.update(PYTHONPATH=str(stage/'source'),PYTHONDONTWRITEBYTECODE='1')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:e[k]='8'
    for fold in range(3):
        for arm in ARMS:
            out=stage/'cells'/f'{arm}-{fold}';out.mkdir()
            args=[sys.executable,str(stage/'threaded_quantile_probe.py'),'cell','--stage',str(stage),'--arm',arm,'--fold',str(fold)]
            with (out/'worker.log').open('x') as log:
                before=time.monotonic();p=subprocess.Popen(args,cwd=stage,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);timed=False
                try:code=p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    timed=True;os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    code=p.returncode
            base.save(out/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed,seconds=time.monotonic()-before));assert code==0 and not timed
    r=audit(stage);r['stage_seconds']=time.monotonic()-start;assert r['stage_seconds']<=390
    base.save(stage/'independent-audit.json',r);base.save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cell','suite','audit']);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS);p.add_argument('--fold',type=int);a=p.parse_args()
    if a.mode=='cell':
        frame,y=base.data(a.stage);budget=base.CELL_BUDGET
        if a.arm=='thread-quantile':budget=base.paired_allowance(json.loads((a.stage/'cells'/f'process-standard-{a.fold}'/'execution.json').read_text())['work_seconds'])
        cell(frame,y,a.stage/'cells'/f'{a.arm}-{a.fold}',a.arm,a.fold,budget)
    elif a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:suite(a.stage)
        except BaseException as error:base.save(a.stage/'FAILED',dict(error=repr(error)));raise
