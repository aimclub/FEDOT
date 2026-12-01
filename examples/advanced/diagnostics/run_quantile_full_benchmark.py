"""Frozen H43 full39x10 paired queue, one worker per host, no retry/adaptation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

HOSTS=('ruthenium','copper','dysprosium')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)


def verify(stage):
    m=json.loads((stage/'manifest.json').read_text())
    assert m['preflight_passed']
    for name,digest in m['files'].items():
        path=stage/name
        assert path.resolve().is_relative_to(stage.resolve()) and sha(path)==digest,name
    return len(m['files'])


def jobs(plan,host):
    assert host in HOSTS and len(plan['tasks'])==39 and plan['folds']==list(range(10))
    assert len({t['name'] for t in plan['tasks']})==39
    result=[]
    for fold in plan['folds']:
        for i,task in enumerate(plan['tasks']):
            pair_index=39*fold+i
            if pair_index%3!=HOSTS.index(host):continue
            order=['baseline','candidate'] if pair_index%2==0 else ['candidate','baseline']
            for side in order:result.append(dict(task=task['name'],suite=task['suite'],fold=fold,side=side,seed=104729+fold))
    assert len(result)==260
    return result


def run_name(job):return f"{job['suite']}.{job['task']}.fold{job['fold']}.{job['side']}"


def command(root,stage,run,job):
    return [str(root/'venvs/automlbenchmark/bin/python'),str(stage/'harness/runbenchmark.py'),
        'FEDOT',job['suite'],'1h8c','-m','local','-p','1','-s','skip','-i',str(root/'input'),
        '-o',str(run/'results'),'-t',job['task'],'-f',str(job['fold']),
        '--session','fedot.h43.'+run_name(job),'--logging=console:info,app:debug,root:info',
        f"--extra=seed={job['seed']}",f"--extra=f._tuner_random_state={job['seed']}",
        '--extra=f._portfolio=false','--extra=f._paid_allrow_tuning=false',
        '--extra=f.parallelization_mode=sequential','--extra=f.n_jobs=8','--extra=f.preset=best_quality',
        '--extra=f.with_tuning=true','--extra=f.final_fit_use_remaining_time=false',
        '--extra=f._save_artifacts=info','--extra=f.logging_level=10',
        '--extra=f._quantile_logit='+str(job['side']=='candidate').lower(),
        f'--extra=f._quantile_logit_evidence={run/"evidence"}',f'--extra=f.cache_dir={run/"cache"}']


def validate(run):
    files=list((run/'results').glob('*/scores/results.csv'))
    if len(files)!=1:raise ValueError('Expected exactly one score artifact')
    with files[0].open(newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==1
    row=rows[0]
    if row.get('info'):raise ValueError(row['info'][:2000])
    assert math.isfinite(float(row['result']))
    assert all(0<=float(row[k])<=3600 for k in ['duration','training_duration'])
    predictions=list((run/'results').glob('*/predictions/**/*'))
    assert any(p.is_file() for p in predictions)
    return dict(valid=True,score_sha=sha(files[0]),duration=float(row['duration']),
                training_duration=float(row['training_duration']))


def main(root,stage,host):
    import fcntl
    from examples.advanced.diagnostics.run_followup import check_idle
    assert stage.resolve().parent==root.resolve()/'experiments/pr1467-diagnostics-20261109'
    with (root/'experiments/pr1467-followup-host.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check_idle();verify(stage)
        plan=json.loads((stage/'protocol.json').read_text());queue=jobs(plan,host)
        save(stage/'STARTED',dict(pid=os.getpid(),host=host,jobs=len(queue),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        (stage/'jobs').mkdir();completed=failed=0;consecutive_infra=0
        for job in queue:
            verify(stage);check_idle()
            name=run_name(job)
            assert '/' not in name and '\\' not in name and '..' not in name
            run=stage/'jobs'/name;run.mkdir();(run/'cache').mkdir();(run/'evidence').mkdir()
            env=os.environ.copy();env.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY',None)
            cache=root.parent/'.cache/official-1h8c'
            env.update(PYTHONPATH=f'{stage}/vendor:{stage}/source:{stage}/harness',AMLB_PATH=str(stage/'harness'),
                PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(root/'tmp'),TMP=str(root/'tmp'),TEMP=str(root/'tmp'),
                JOBLIB_TEMP_FOLDER=str(root/'tmp'),XDG_CACHE_HOME=str(cache),XDG_CONFIG_HOME=str(cache/'openml-config'),
                MPLCONFIGDIR=str(cache/'matplotlib'),NUMBA_CACHE_DIR=str(cache/'numba'))
            for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='8'
            args=command(root,stage,run,job);save(run/'STARTED',dict(job=job,command=args,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            start=time.monotonic()
            with (run/'run.log').open('x') as log:
                p=subprocess.Popen(args,cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                timed=False
                try:code=p.wait(timeout=3900)
                except subprocess.TimeoutExpired:
                    timed=True;os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    code=p.returncode
            save(run/'process.json',dict(pid=p.pid,exit_code=code,timed_out=timed,seconds=time.monotonic()-start))
            try:
                assert code==0 and not timed
                save(run/'COMPLETE',validate(run));completed+=1;consecutive_infra=0
            except Exception as exc:
                message=str(exc);save(run/'FAILED',dict(error=repr(exc)));failed+=1
                infra=any(x in message for x in ['No module named','No such file or directory','ConnectionError','authentication'])
                consecutive_infra=consecutive_infra+1 if infra else 0
            # Retain append-only progress; never reuse/retry STARTED directories.
            save(stage/f'progress-{completed+failed:03d}.json',dict(completed=completed,failed=failed,total=len(queue)))
            check_idle()
            if consecutive_infra>=3:raise RuntimeError('Three infrastructure failures: stop without automatic retry')
        save(stage/'QUEUE_FINISHED',dict(completed=completed,failed=failed,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);p.add_argument('--host',choices=HOSTS,required=True)
    a=p.parse_args()
    try:main(a.root,a.stage,a.host)
    except BaseException as exc:
        if not (a.stage/'QUEUE_FAILED').exists():save(a.stage/'QUEUE_FAILED',dict(error=repr(exc)))
        raise
