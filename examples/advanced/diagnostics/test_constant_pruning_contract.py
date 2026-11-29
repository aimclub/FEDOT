import importlib.util
import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.constant_pruning_contract import constant_columns,experiment,audit_output


def test_exact_constant_not_near_constant_or_missing_mixture():
    frame=pd.DataFrame(dict(a=[1]*1001,b=[1]*1000+[2],c=[1]*1000+[np.nan],d=[np.nan]*1001))
    assert constant_columns(frame)==['a','d']
    with pytest.raises(ValueError):constant_columns(frame[['a','d']])


@pytest.mark.skipif(importlib.util.find_spec('lightgbm') is None,reason='Host learner required')
def test_actual_fixed_pair_and_corruption_rejected(tmp_path):
    rng=np.random.RandomState(104768);y=np.arange(90)%3
    frame=pd.DataFrame(rng.normal(size=(90,4)),columns=['a','b','c','d']);frame['a']+=y
    frame['constant']=7;frame['missing']=np.nan
    experiment(frame,y,tmp_path,smoke=True)
    result=audit_output(frame,y,tmp_path,smoke=True)
    assert result['probability_preservation_passed'] and result['dropped']==['constant','missing']
    with np.load(tmp_path/'probabilities.npz') as z:arrays={k:z[k] for k in z.files}
    # Preserve good artifact before intentional corruption; audit performs no fit/predict.
    import shutil
    shutil.copy2(tmp_path/'probabilities.npz',tmp_path/'original-probabilities.npz')
    arrays['pruned']=arrays['pruned'].copy();arrays['pruned'][0,0]=2
    np.savez_compressed(tmp_path/'probabilities.npz',**arrays)
    with pytest.raises(AssertionError):audit_output(frame,y,tmp_path,smoke=True)
