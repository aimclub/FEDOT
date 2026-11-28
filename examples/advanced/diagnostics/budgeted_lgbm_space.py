"""Experimental small-budget search, inspired by LightAutoML BoostLGBM.

Independent implementation; use existing FEDOT domains and keep incumbent params.
No shared/default search-space mutation. Source evidence in automl_source_study_20261128.md.
"""
from copy import deepcopy

KEYS=('colsample_bytree','num_leaves')


def selected_keys(estimated_trials):
    if type(estimated_trials) is not int or estimated_trials<1:
        raise ValueError('Positive integer trial estimate required')
    return KEYS if estimated_trials<=30 else None


def limited_space(graph,estimated_trials):
    """None means preserve original caller search; no policy for larger budgets."""
    if selected_keys(estimated_trials) is None:return None
    if len(graph)!=2 or graph[0]['operation']!='lgbm' or graph[0]['parents']!=[1] or graph[1]['operation']!='scaling':
        raise ValueError('This experiment supports only lgbm <- scaling')
    from hyperopt import hp
    from fedot.core.pipelines.tuning.search_space import PipelineSearchSpace
    original=PipelineSearchSpace().parameters_per_operation['lgbm']
    operations={}
    for node in graph:
        operations[node['operation']]={key:dict(**{'hyperopt-dist':hp.choice,'sampling-scope':[[deepcopy(value)]],'type':'categorical'})
                                      for key,value in node['params'].items()}
    for key in KEYS:operations['lgbm'][key]=deepcopy(original[key])
    return PipelineSearchSpace(operations,replace_default_search_space=True)


def check_proposal(native,proposal):
    """Audit graph changes independently of Hyperopt's parameter encoding."""
    if len(native)!=len(proposal):raise ValueError('Node count changed')
    for old,new in zip(native,proposal):
        if old['operation']!=new['operation'] or old['parents']!=new['parents']:raise ValueError('Topology changed')
        variable=set(KEYS) if old['operation']=='lgbm' else set()
        a={k:v for k,v in old['params'].items() if k not in variable}
        b={k:v for k,v in new['params'].items() if k not in variable}
        if a!=b:raise ValueError('Frozen parameters changed')
    p=proposal[0]['params']
    if not .4<=p['colsample_bytree']<=1 or not 2<=p['num_leaves']<=256 or int(p['num_leaves'])!=p['num_leaves']:
        raise ValueError('Outside original FEDOT domains')
