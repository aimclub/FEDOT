"""Read-only H36 failure audit: input pandas roles differ from post-FEDOT roles."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


def audit(stage):
    sys.path.insert(0,str(stage))
    from train_redundancy_contract import independent_groups, verify, sha
    count=verify(stage)
    assert (stage/'FAILED').exists() and not (stage/'COMPLETE').exists()
    f=pd.read_pickle(stage/'train-frame.pkl');r=json.loads((stage/'result.json').read_text())
    assert f.shape==(7413,800) and f.dtypes.astype(str).value_counts().to_dict()=={'float64':784,'uint8':16}
    assert r['categorical_columns']==[] and r['rows']==7413 and r['input_columns']==800
    assert r['mapping']==independent_groups(f)
    assert r['input_sha256']==sha(stage/'train-frame.pkl')=='ad782296d101ef98b07affe6c4ddba1b5f370254341456df29bd06b72863e9b0'
    assert r['model_fits']==0 and not r['targets_read'] and r['scan_seconds']<=60
    assert r['environment']==dict(PYTHONPATH=str(stage/'source'),FEDOT_OPERATION_DEFAULTS_OVERLAY=None)
    process=json.loads((stage/'process.json').read_text())
    assert process['exit_code']==1 and not process['timed_out'] and process['seconds']<=150
    assert 'assert len(cats)==85' in (stage/'suite.log').read_text()
    groups=[]
    for representative in dict.fromkeys(r['mapping']['dropped'].values()):
        columns=[representative]+[c for c,rep in r['mapping']['dropped'].items() if rep==representative]
        groups.append(dict(columns=columns,unique_with_missing=int(f[representative].nunique(dropna=False)),
                           dtype=str(f[representative].dtype)))
    return dict(original_stage_passed=False,numeric_result_verified=True,categorical_main_tested=False,
                failure='Audit assumed 85 pandas categories; 85 refers to post-FEDOT inferred roles, not retained raw frame',
                verified_files=count,result_sha256=sha(stage/'result.json'),input_sha256=r['input_sha256'],
                dropped=r['mapping']['dropped'],groups=groups,scan_seconds=r['scan_seconds'],
                process=process,model_fits=0,quality_tested=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    print(json.dumps(audit(a.stage),indent=2))
