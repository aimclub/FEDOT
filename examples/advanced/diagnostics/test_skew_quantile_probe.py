import numpy as np
import pandas as pd
import pytest
from examples.advanced.diagnostics.skew_quantile_probe import SkewRepresentation,cell,audit_cell,data


def test_fit_only_role_selection_schema_and_out_of_range():
    f=pd.DataFrame(dict(skew=np.exp(np.arange(20)/3),normal=np.arange(20,dtype=float),
                        integer=np.arange(20,dtype='uint8'),boolean=np.arange(20)%2,missing=[np.nan]*20))
    p=SkewRepresentation(True).fit(f);assert p.selected==[0]
    before=p.arrays()['quantiles'].copy();future=f.copy();future['skew']=1e99
    assert np.isfinite(p.transform(future)).all() and np.array_equal(before,p.arrays()['quantiles'])
    assert SkewRepresentation(False).fit(f).selected==[]
    with pytest.raises(ValueError):p.transform(f[f.columns[::-1]])


def test_real_fit_and_readonly_reconstruction_rejects_tampering(tmp_path):
    f,y=data(tmp_path,smoke=True)
    for side in ['standard','quantile']:
        out=tmp_path/side;out.mkdir();cell(f,y,out,side,0)
        r=audit_cell(f,y,out,side,0);assert r['converged']
    import json
    out=tmp_path/'quantile';original=(out/'result.json').read_text()
    (out/'original-result.json').write_text(original)
    r=json.loads(original);r['selected_columns']=[]
    (out/'result.json').write_text(json.dumps(r))
    with pytest.raises(AssertionError):audit_cell(f,y,out,'quantile',0)
