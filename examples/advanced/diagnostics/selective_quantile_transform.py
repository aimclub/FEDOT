"""Experimental transform-only follow-up to H42, no model/runtime mutation.

H42 replaces 776-780 of800 standardized columns with quantiles. Avoid doing
standardization that would immediately be overwritten. Reuse the SAME fitted
statistics and quantile state; no change in role selection, thresholds or fit.
Correctness tested; no end-to-end runtime saving is claimed.
"""
import numpy as np


def transform_without_overwritten_scaling(rep, frame):
    if list(frame)!=rep.columns or [str(t) for t in frame.dtypes]!=rep.dtypes:
        raise ValueError('Feature schema mismatch')
    if not rep.selected:
        return rep.transform(frame)
    x=rep.impute(frame)
    selected=np.asarray(rep.selected,dtype=int)
    ordinary=np.ones(x.shape[1],dtype=bool);ordinary[selected]=False
    out=np.empty_like(x)
    # Same subtract-then-divide order as StandardScaler.transform.
    other=x[:,ordinary].copy()
    other-=rep.scale.mean_[ordinary];other/=rep.scale.scale_[ordinary]
    out[:,ordinary]=other
    out[:,selected]=rep.quantile.transform(x[:,selected])
    assert out.shape==frame.shape and np.isfinite(out).all()
    return out
