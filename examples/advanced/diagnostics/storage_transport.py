"""H155 preflight: synthetic real AMLB caller/callee/adapter/Fedot evolution."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


def child(dataset,config):
    from examples.advanced.diagnostics.adapter_cv_probe import load_adapter
    stage=Path(config.h155_stage);run=stage/'preflight'/('storage-'+config.h155_side)
    from fedot.api.api_utils import api_composer
    with patch.object(api_composer, 'DEFAULT_TUNING_ITERATIONS_NUMBER', 4):
        response=load_adapter(stage).run(dataset,config)
    pr=np.asarray(response['probabilities']);truth=np.asarray(response['truth']).ravel()
    assert pr.shape==(30,3) and np.isfinite(pr).all() and np.allclose(pr.sum(axis=1),1)
    assert np.array_equal(truth,np.arange(120)[90:]%3)
    assert np.array_equal(np.asarray(response['predictions']).ravel(),np.argmax(pr,axis=1))
    with (run/'predictions.npz').open('xb') as f:np.savez_compressed(f,probabilities=pr,truth=truth)
    return response


def parent(stage,side):
    from amlb.data import DatasetType
    from amlb.utils import Namespace
    from frameworks.shared import caller
    import frameworks.FEDOT as framework
    from sklearn.preprocessing import LabelEncoder
    run=stage/'preflight'/('storage-'+side);run.mkdir();(run/'cache').mkdir();(run/'evidence').mkdir();(run/'transport').mkdir()
    cache=Path(tempfile.mkdtemp(prefix='h155-smoke-',dir='/dev/shm'))
    rng=np.random.RandomState(105157);x=rng.normal(size=(120,6));y=np.arange(120)%3;x[:,0]=np.exp(2*x[:,0]);x[:,1]+=2*y
    frame=pd.DataFrame(x,columns=[f'x{i}' for i in range(6)]);encoder=LabelEncoder().fit(y[:90])
    dataset=SimpleNamespace(type=DatasetType.multiclass,
        target=SimpleNamespace(label_encoder=SimpleNamespace(classes=encoder.classes_,transform=encoder.transform)),
        train=SimpleNamespace(X=frame.iloc[:90].copy(),y=pd.DataFrame({'target':y[:90]})),
        test=SimpleNamespace(X=frame.iloc[90:].copy(),y=pd.DataFrame({'target':y[90:]})),release=lambda:None)
    config=Namespace(name='h155-synthetic',type='classification',metric='logloss',cores=8,seed=105155,
        max_runtime_seconds=240,job_timeout_seconds=300,output_predictions_file=None,h155_stage=str(stage),h155_side=side,
        framework_params=dict(preset='best_quality',n_jobs=8,cv_folds=3,with_tuning=True,
            parallelization_mode='sequential',final_fit_use_remaining_time=False,num_of_generations=1,pop_size=4,
            _portfolio=False,_paid_allrow_tuning=False,_tuner_random_state=105155,
            _evolution_h106=(side=='candidate'),_h106_evidence=str(run/'evidence'),cache_dir=str(cache),logging_level=30,history_dir=str(cache/'generation-snapshots')))
    class Retained:
        def __init__(self,**kwargs):self.path=tempfile.mkdtemp(dir=run/'transport',**kwargs)
        def __enter__(self):return self.path
        def __exit__(self,*args):return False
    real=caller.run_in_venv
    def launch(caller_file,script_file,**kwargs):
        assert script_file=='exec.py'
        return real(caller_file,str(stage/'storage_transport.py'),'child',
            python_exec=str(stage/'harness/frameworks/FEDOT/venv/bin/python'),**kwargs)
    before=time.monotonic()
    with patch.object(caller,'run_in_venv',launch),patch.object(caller,'TemporaryDirectory',Retained),patch.object(caller,'rconfig',lambda:Namespace(root_dir=str(stage/'harness'),monitoring=Namespace(statistics=[]))):
        response=framework.run_fedot_tabular(dataset,config)
    # Caller returns metadata; full raw predictions stay in retained transport.
    assert response['training_duration']<=240 and time.monotonic()-before<=320
    with np.load(run/'predictions.npz') as z:assert z['probabilities'].shape==(30,3)
    with (run/'result.json').open('x') as f:json.dump(dict(seconds=time.monotonic()-before,response=response,
        valid_predictions=True),f,indent=2,default=str)
    if side in ('candidate','baseline'):
        events=[json.loads(l) for l in (run/'evidence/operations.jsonl').read_text().splitlines()]
        assert events[0]['status']=='installed'
        assert all(e['candidate']==(side=='candidate') for e in events)
        assert all(any(e['status']==s for e in events) for s in ('fit_start','compose_start','compose_end','fit_end'))
        assert not any(e.get('active') for e in events) or side=='candidate'
    assert list(cache.glob('*.operations_db'))
    # Only the disposable synthetic cache in this fresh private temporary directory.
    import shutil
    assert cache.parent==Path('/dev/shm') and cache.name.startswith('h155-smoke-') and cache.resolve()==cache
    shutil.rmtree(cache)
    print(json.dumps({'side':side,'response':response,'valid_predictions':True},default=str))


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='child':
        from frameworks.shared.callee import call_run
        call_run(child)
    else:
        p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--side',choices=['baseline','candidate'],required=True)
        a=p.parse_args();parent(a.stage,a.side)
