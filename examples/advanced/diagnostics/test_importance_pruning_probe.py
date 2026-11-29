import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.importance_pruning_probe import keep_positive,fit_one


def test_strict_gain_and_schema_validation():
    assert keep_positive(['z','a','b'],[1,0,.001])==['z','b']
    for values in [[0,0,0],[1,np.nan,2],[1,-1,2],[1,2]]:
        with pytest.raises(ValueError):keep_positive(['z','a','b'],values)


def test_actual_fit_selection_ignores_validation_labels(tmp_path):
    from lightgbm import Booster
    from sklearn.model_selection import StratifiedKFold
    rng=np.random.RandomState(104771);y=np.arange(120)%3
    f=pd.DataFrame(rng.normal(size=(120,5)),columns=['a','b','c','d','e']);f['a']+=y;f['constant']=1
    train,valid=next(StratifiedKFold(3,shuffle=True,random_state=42).split(f,y))
    params=dict(n_estimators=4,n_jobs=8,random_state=104735,verbosity=-1,min_child_weight=1.)
    out=tmp_path/'a';out.mkdir();fit_one(f,y,train,valid,list(f),out,params)
    model=Booster(model_file=str(out/'model.txt'));kept=keep_positive(list(f),model.feature_importance('gain'))
    assert 'constant' not in kept
    changed=y.copy();changed[valid]=(changed[valid]+1)%3
    other=tmp_path/'b';other.mkdir();fit_one(f,changed,train,valid,kept,other,params)
    with np.load(out/'arrays.npz') as a,np.load(other/'arrays.npz') as b:assert np.array_equal(a['probs'],b['probs'])
