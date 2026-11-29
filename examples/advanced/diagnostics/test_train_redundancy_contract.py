import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.train_redundancy_contract import TrainDuplicateFilter, independent_groups


def test_exact_values_roles_missing_and_large_integers():
    f=pd.DataFrame(dict(a=[0.,1.,np.nan,3.], b=[-0.,1.,np.nan,3.],
                        shifted=[1.,2.,np.nan,4.], mask=[0.,1.,2.,np.nan],
                        big=np.array([2**60,2**60+1,2**60+2,2**60+3],dtype='int64'),
                        other=np.array([2**60,2**60+2,2**60+2,2**60+3],dtype='int64'),
                        c=pd.Categorical(['a','b',None,'a']), d=pd.Categorical(['z','y',None,'z']),
                        e=pd.Categorical(['z','y','z',None])))
    policy=TrainDuplicateFilter().fit(f)
    assert policy.dropped==dict(b='a',d='c')
    assert policy.record()==independent_groups(f)
    assert policy.transform(f).index.equals(f.index)


def test_full_rows_no_sampling_and_fixed_predict_mapping():
    f=pd.DataFrame(dict(a=np.arange(6001),b=np.arange(6001),c=np.arange(6001)))
    f.loc[6000,'c']=-1
    p=TrainDuplicateFilter().fit(f)
    assert p.dropped=={'b':'a'}
    test=f.copy(); test.loc[0,'b']=99
    assert list(p.transform(test))==['a','c'] and p.dropped=={'b':'a'}
    with pytest.raises(ValueError): p.transform(test[['c','b','a']])
    with pytest.raises(ValueError): p.transform(test.astype('float64'))


def test_unseen_categories_do_not_refit_and_fit_is_target_free():
    f=pd.DataFrame(dict(a=pd.Categorical(['x','y','x']),b=pd.Categorical(['a','b','a'])))
    p=TrainDuplicateFilter().fit(f)
    test=pd.DataFrame(dict(a=pd.Categorical(['new','x']),b=pd.Categorical(['changed','b'])))
    assert p.transform(test)['a'].tolist()==['new','x'] and p.dropped=={'b':'a'}
    with pytest.raises(TypeError): TrainDuplicateFilter().fit(pd.DataFrame({'a':['x','y']}))
    with pytest.raises(ValueError): TrainDuplicateFilter().fit(pd.DataFrame([[1,2]],columns=['a','a']))
