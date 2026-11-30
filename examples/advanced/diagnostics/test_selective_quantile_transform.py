import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.skew_quantile_probe import SkewRepresentation
from examples.advanced.diagnostics.selective_quantile_transform import transform_without_overwritten_scaling


@pytest.mark.parametrize('enabled',[False,True])
def test_exact_transform_with_roles_missing_and_extreme_values(enabled):
    rng=np.random.RandomState(104774)
    fit=pd.DataFrame(dict(skew=np.exp(2*rng.normal(size=100)),ordinary=rng.normal(size=100),
        integer=np.arange(100,dtype='uint8'),constant=np.ones(100),missing=np.full(100,np.nan)))
    rep=SkewRepresentation(enabled).fit(fit)
    assert (0 in rep.selected)==enabled
    state={k:v.copy() for k,v in rep.arrays().items()}
    future=fit.iloc[:9].copy();future.loc[0,'skew']=1e90;future.loc[1,'ordinary']=np.inf;future.loc[2,'skew']=np.nan
    assert np.array_equal(rep.transform(future),transform_without_overwritten_scaling(rep,future))
    for k,v in state.items():assert np.array_equal(v,rep.arrays()[k],equal_nan=True)
    with pytest.raises(ValueError):transform_without_overwritten_scaling(rep,future[future.columns[::-1]])
