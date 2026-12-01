from datetime import timedelta
import json
import pickle
import time
import sys
import os
from unittest.mock import patch
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from examples.advanced.diagnostics import quantile_logit_integration as q


def data(classes=3):
    from fedot.core.data.data import InputData
    from fedot.core.repository.tasks import Task,TaskTypesEnum
    from fedot.core.repository.dataset_types import DataTypesEnum
    rng=np.random.RandomState(104775);x=rng.normal(size=(120,6));x[:,0]=np.exp(2*x[:,0]);y=np.arange(120)%classes
    x[:,1]+=y
    return InputData(idx=np.arange(120),features=x,target=y,task=Task(TaskTypesEnum.classification),data_type=DataTypesEnum.table)


def pipeline():
    from fedot.core.pipelines.pipeline_builder import PipelineBuilder
    return PipelineBuilder().add_node('scaling').add_node('logit',params={'C':1.,'solver':'lbfgs','max_iter':100}).build()


@pytest.mark.skipif(sys.platform=='win32',reason='Full FEDOT tests use host venv: local pyarrow dataset DLL unavailable')
def test_real_pipeline_roles_serialization_params_and_fit_deadline(tmp_path):
    q.install(tmp_path)
    try:
        d=data();p=pipeline();p.replace_n_jobs_in_nodes(8);identifier=p.root_node.descriptive_id
        from fedot.core.pipelines.pipeline import Pipeline
        real=Pipeline._fit;seen=[]
        def capture(pipe,*args,**kwargs):
            seen.append(pipe.root_node.descriptive_id);return real(pipe,*args,**kwargs)
        with patch.object(Pipeline,'_fit',capture):p.fit(d,time_constraint=timedelta(seconds=10),n_jobs=8)
        assert seen==[identifier]  # clocks never alter graph/cache identity
        model=p.root_node.fitted_operation
        assert isinstance(model,q.QuantileLogisticRegression)
        assert model.quantile_evidence_['active'] and model.quantile_evidence_['budget']<=q.CEILING
        assert model._representation.selected and q._KEY not in p.root_node.parameters
        assert type(clone(model)) is q.QuantileLogisticRegression
        pr=p.predict(d,output_mode='full_probs').predict
        assert pr.shape==(120,3) and np.isfinite(pr).all() and np.allclose(pr.sum(axis=1),1)
        restored=pickle.loads(pickle.dumps(p))
        assert np.array_equal(pr,restored.predict(d,output_mode='full_probs').predict)
        (tmp_path/'evidence-summary.json').write_text(json.dumps(model.quantile_evidence_,default=str))
    finally:q.uninstall_for_test()


@pytest.mark.skipif(sys.platform=='win32',reason='Full FEDOT tests use host venv: local pyarrow dataset DLL unavailable')
def test_binary_original_path_and_graph_guard(tmp_path):
    d=data(2);a=pipeline();a.fit(d,time_constraint=timedelta(seconds=10),n_jobs=8)
    expected=a.predict(d,output_mode='full_probs').predict
    q.install(tmp_path)
    try:
        b=pipeline();b.fit(d,time_constraint=timedelta(seconds=10),n_jobs=8)
        assert type(b.root_node.fitted_operation) is LogisticRegression
        assert np.array_equal(expected,b.predict(d,output_mode='full_probs').predict)
        from fedot.core.pipelines.pipeline_builder import PipelineBuilder
        assert not q.graph_eligible(PipelineBuilder().add_node('logit').build())
        assert q._KEY not in b.root_node.parameters
    finally:q.uninstall_for_test()


def test_role_selection_never_quantiles_encoded_features():
    x=np.column_stack([np.exp(np.arange(30)/3),np.exp(np.arange(30)/3),np.arange(30)%2])
    rep=q.RoleQuantiles().fit(x,np.array([True,False,True]))
    assert rep.selected==[0]
    before=rep.quantile.quantiles_.copy();assert np.isfinite(rep.transform(x*1e8)).all()
    assert np.array_equal(before,rep.quantile.quantiles_)


def test_no_budget_rejects_before_model_fit():
    model=q.QuantileLogisticRegression();model._pipeline_deadline=time.monotonic()-1;model._float_mask=[True,True]
    with pytest.raises(TimeoutError):model.fit(np.zeros((12,2)),np.arange(12)%3)


@pytest.mark.skipif(not os.environ.get('H43_STAGE'),reason='Requires NEW isolated AMLB adapter')
def test_actual_factory_and_fedot_fit_refit(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from examples.advanced.diagnostics.adapter_cv_probe import load_adapter
    adapter=load_adapter(Path(os.environ['H43_STAGE']))
    cache=tmp_path/'cache';cache.mkdir();evidence=tmp_path/'evidence';evidence.mkdir()
    config=SimpleNamespace(type='classification',seed=104776,
        framework_params={'_quantile_logit':True,'_quantile_logit_evidence':str(evidence)})
    try:
        model=adapter._make_fedot(config,'neg_log_loss',dict(n_jobs=8,with_tuning=False,
            parallelization_mode='sequential',cache_dir=str(cache),preset='best_quality'),.5,.15)
        d=data();model.fit(d.features,d.target,predefined_model=pipeline())
        pr=model.predict_proba(d.features)
        assert pr.shape==(120,3) and np.isfinite(pr).all() and np.allclose(pr.sum(axis=1),1)
        assert isinstance(model.current_pipeline.root_node.fitted_operation,q.QuantileLogisticRegression)
        assert any(json.loads(l).get('active') for l in (evidence/'operations.jsonl').read_text().splitlines())
    finally:q.uninstall_for_test()
