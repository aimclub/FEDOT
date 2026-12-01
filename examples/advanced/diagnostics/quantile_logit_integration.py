"""Opt-in H43 integration; imported only by a NEW isolated AMLB adapter.

Eligible graph: exactly primary scaling -> multinomial lbfgs logit. All other
graphs/tasks/solvers retain the original strategy. No installed-source edits.
"""
from contextlib import contextmanager
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import threading
import time

from joblib import parallel_backend
import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from threadpoolctl import threadpool_limits

CEILING=7.191119999624789  # H42 unchanged absolute operation ceiling
_LOCK=threading.RLock()
_INSTALLED=False
_EVIDENCE=None
_ORIGINALS=None
_KEY='_experimental_quantile_pipeline_deadline'
_ACTIVE_DEADLINE=None
_PIPELINE_LOCK=threading.Lock()


def event(value):
    if _EVIDENCE is not None:
        value=dict(value,pid=os.getpid())
        with (_EVIDENCE/'operations.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(value,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


class RoleQuantiles:
    def fit(self,x,float_mask):
        x=np.asarray(x,dtype=float);self.width=x.shape[1]
        frame=pd.DataFrame(x).replace([np.inf,-np.inf],np.nan)
        self.medians=frame.median().fillna(0).to_numpy()
        skew=frame.skew().to_numpy()
        self.selected=[i for i in range(self.width) if float_mask[i] and frame[i].nunique()>2
                       and np.isfinite(skew[i]) and abs(skew[i])>.99]
        filled=self.impute(x);self.scaler=StandardScaler().fit(filled)
        self.quantile=None
        if self.selected:
            self.quantile=QuantileTransformer(n_quantiles=min(1000,len(x)),output_distribution='normal',
                subsample=10000,random_state=104769).fit(filled[:,self.selected])
        return self

    def impute(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.width:raise ValueError('Quantile feature schema changed')
        return np.where(np.isfinite(x),x,self.medians)

    def transform(self,x):
        filled=self.impute(x);result=self.scaler.transform(filled)
        if self.selected:result[:,self.selected]=self.quantile.transform(filled[:,self.selected])
        return result


class QuantileLogisticRegression(LogisticRegression):
    # Inherit sklearn's exact public constructor/get_params/clone contract.
    def fit(self,x,y,sample_weight=None):
        started=time.monotonic();remaining=self._pipeline_deadline-started
        budget=min(CEILING,remaining)
        if budget<=0:raise TimeoutError('No pipeline time remains for quantile logit')
        # Same1s reserve when possible; smaller enclosing budgets keep20%.
        reserve=min(1.,.2*budget);deadline=started+budget-reserve
        self._representation=None;trace=dict(status='started',budget=budget,reserve=reserve,
            pipeline_remaining=remaining,rows=len(x),columns=np.shape(x)[1],params=self.get_params(),
            float_columns=int(np.sum(self._float_mask)))
        event(trace)
        try:
            representation=RoleQuantiles().fit(x,self._float_mask)
            transformed=representation.transform(x) if representation.selected else np.asarray(x)
            if time.monotonic()>=deadline:raise TimeoutError('Quantile preprocessing exhausted model allocation')
            trace.update(selected_columns=representation.selected,prep_seconds=time.monotonic()-started)
            callbacks=[];optimization={}
            original=optimize.minimize
            def observed(*args,**kwargs):
                if kwargs.get('method')!='L-BFGS-B' or kwargs.get('callback') is not None:
                    raise RuntimeError('Unexpected optimizer contract')
                def stop(xk):
                    callbacks.append(time.monotonic()-started)
                    if time.monotonic()>=deadline:raise StopIteration
                kwargs['callback']=stop
                result=original(*args,**kwargs)
                optimization.update(status=int(result.status),iterations=int(result.nit),
                                    callbacks=len(callbacks),last_callback=callbacks[-1] if callbacks else None)
                return result
            with _LOCK,threadpool_limits(limits=8),parallel_backend('threading',n_jobs=8):
                optimize.minimize=observed
                try:super().fit(transformed,y,sample_weight=sample_weight)
                finally:optimize.minimize=original
            self._representation=representation if representation.selected else None
            trace.update(status='complete',seconds=time.monotonic()-started,optimizer=optimization,
                         active=bool(representation.selected))
            self.quantile_evidence_=trace
            event(trace)
            return self
        except BaseException as exc:
            event(dict(trace,status='failed',seconds=time.monotonic()-started,error=type(exc).__name__))
            raise

    def decision_function(self,x):
        rep=getattr(self,'_representation',None)
        return super().decision_function(rep.transform(x) if rep is not None else x)


def graph_eligible(pipeline):
    nodes=pipeline.nodes
    return (len(nodes)==2 and pipeline.root_node.operation.operation_type.split('/')[0]=='logit'
            and len(pipeline.root_node.nodes_from or [])==1
            and pipeline.root_node.nodes_from[0].operation.operation_type.split('/')[0]=='scaling'
            and not pipeline.root_node.nodes_from[0].nodes_from)


def install(evidence_dir):
    global _INSTALLED,_EVIDENCE,_ORIGINALS
    path=Path(evidence_dir)
    if not path.is_dir():raise ValueError('Prepare exclusive evidence directory before installation')
    if _INSTALLED:
        if path!=_EVIDENCE:raise RuntimeError('Cannot change evidence sink in a running process')
        return
    from fedot.core.operations.evaluation.evaluation_interfaces import SkLearnEvaluationStrategy
    from fedot.core.operations.operation_parameters import OperationParameters
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.preprocessing.data_types import TYPE_TO_ID
    from fedot.utilities.random import ImplementationRandomStateHandler
    original_pipeline=Pipeline.fit;original_strategy=SkLearnEvaluationStrategy.fit
    _ORIGINALS=(original_pipeline,original_strategy);_EVIDENCE=path

    def pipeline_fit(self,input_data,time_constraint=None,n_jobs=1,predictions_cache=None,fold_id=None):
        global _ACTIVE_DEADLINE
        if not graph_eligible(self):
            return original_pipeline(self,input_data,time_constraint=time_constraint,n_jobs=n_jobs,
                                     predictions_cache=predictions_cache,fold_id=fold_id)
        cap=time_constraint.total_seconds() if time_constraint is not None else CEILING
        if not math.isfinite(cap) or cap<=0:raise ValueError('Invalid pipeline deadline')
        if not _PIPELINE_LOCK.acquire(blocking=False):raise RuntimeError('Quantile hook requires sequential pipeline fitting')
        # func_timeout executes _fit in a thread, so a process-local scope is
        # required. Do NOT put wall-clock values in graph parameters/cache IDs.
        _ACTIVE_DEADLINE=time.monotonic()+.9*cap
        try:
            return original_pipeline(self,input_data,time_constraint=time_constraint,n_jobs=n_jobs,
                                     predictions_cache=predictions_cache,fold_id=fold_id)
        finally:
            _ACTIVE_DEADLINE=None;_PIPELINE_LOCK.release()

    def strategy_fit(self,train_data):
        params=self.params_for_fit.to_dict();deadline=_ACTIVE_DEADLINE
        if deadline is None or self.operation_type!='logit':return original_strategy(self,train_data)
        original_params=self.params_for_fit;self.params_for_fit=OperationParameters(**params)
        try:
            x=np.asarray(train_data.features);y=np.asarray(train_data.target)
            types=(train_data.supplementary_data.col_type_ids or {}).get('features')
            eligible=(x.ndim==2 and self.operation_type=='logit' and params.get('solver','lbfgs')=='lbfgs'
                      and params.get('multi_class','auto')!='ovr' and y.size==len(x)
                      and np.unique(y).size>2 and types is not None and len(types)==x.shape[1]
                      and x.ndim==2 and len(x)>=3)
            if not eligible:
                event(dict(status='original_fallback',reason='task_solver_or_roles'))
                return original_strategy(self,train_data)
            model=QuantileLogisticRegression(**params)
            model._pipeline_deadline=deadline
            model._float_mask=np.asarray(types)==TYPE_TO_ID[float]
            with ImplementationRandomStateHandler(implementation=model):model.fit(x,y.ravel())
            return model
        finally:self.params_for_fit=original_params

    Pipeline.fit=pipeline_fit;SkLearnEvaluationStrategy.fit=strategy_fit;_INSTALLED=True
    event(dict(status='installed',ceiling=CEILING,eligible_graph='primary scaling -> multiclass lbfgs logit'))


def uninstall_for_test():
    global _INSTALLED,_EVIDENCE,_ORIGINALS
    if _INSTALLED:
        from fedot.core.pipelines.pipeline import Pipeline
        from fedot.core.operations.evaluation.evaluation_interfaces import SkLearnEvaluationStrategy
        Pipeline.fit,SkLearnEvaluationStrategy.fit=_ORIGINALS
    _INSTALLED=False;_EVIDENCE=None;_ORIGINALS=None
