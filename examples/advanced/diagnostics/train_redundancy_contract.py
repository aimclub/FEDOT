"""H36: full-TRAIN duplicate-feature screening; independent AutoGluon-inspired policy.

No targets, model fitting, prediction, OpenML or framework imports. Not core policy.
Categorical equivalence is empirical on TRAIN, not guaranteed on future rows.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False)
    with path.open('x', encoding='utf8') as f: f.write(payload)


def verify(stage):
    m = json.loads((stage/'manifest.json').read_text())
    for name, digest in m['files'].items():
        assert sha(stage/name)==digest, name
    return len(m['files'])


class TrainDuplicateFilter:
    """Keep first column, exact numeric dtype/value or categorical partition.

    Require equal missing masks for categorical matches (stricter than upstream).
    Numeric bijections are NOT duplicates; no float64 casting or sample shortcuts.
    Fit takes features only. Transform reuses fixed names and never learns from test.
    """
    def fit(self, frame):
        if not frame.columns.is_unique or len(frame)==0 or not all(isinstance(c,str) for c in frame):
            raise ValueError('Need nonempty rows and unique string column names')
        self.columns = list(frame.columns)
        self.dtypes = [str(frame[c].dtype) for c in frame]
        buckets, representations, self.dropped, self.kept = {}, {}, {}, []
        for col in frame:
            s = frame[col]; cat = isinstance(s.dtype, pd.CategoricalDtype)
            if cat:
                values = pd.Series(pd.factorize(s, sort=False)[0], index=s.index)
                role = 'category'
            elif pd.api.types.is_numeric_dtype(s.dtype):
                values = s.copy()
                # Normalize signed zero, retaining dtype (large integers stay exact).
                values.loc[values.eq(0)] = 0
                role = str(s.dtype)
            else:
                raise TypeError('Explicit numeric/category roles required: '+col)
            mask = s.isna().to_numpy()
            fingerprint = hashlib.sha256(pd.util.hash_pandas_object(values, index=False).values.tobytes()+mask.tobytes()).hexdigest()
            key = (role, fingerprint)
            match = next((other for other in buckets.get(key, [])
                          if values.equals(representations[other]) and np.array_equal(mask, frame[other].isna())), None)
            if match is None:
                buckets.setdefault(key, []).append(col); representations[col] = values; self.kept.append(col)
            else: self.dropped[col] = match
        return self

    def transform(self, frame):
        if list(frame.columns)!=self.columns or [str(frame[c].dtype) for c in frame]!=self.dtypes:
            raise ValueError('Prediction schema/order/type changed')
        return frame.loc[:, self.kept].copy()

    def record(self):
        return dict(columns=self.columns, dtypes=self.dtypes, kept=self.kept, dropped=self.dropped)


def independent_groups(frame):
    """Separate exhaustive signatures: Python scalars/dictionaries, no hash_pandas."""
    seen, dropped, kept = {}, {}, []
    for col in frame:
        s = frame[col]; cat = isinstance(s.dtype, pd.CategoricalDtype)
        labels = {}; signature = []
        for value in s.tolist():
            if pd.isna(value): signature.append(('missing',))
            elif cat:
                if value not in labels: labels[value] = len(labels)
                signature.append(('value', labels[value]))
            else: signature.append(('value', value))
        key = ('category' if cat else str(s.dtype), tuple(signature))
        if key in seen: dropped[col] = seen[key]
        else: seen[key] = col; kept.append(col)
    return dict(columns=list(frame.columns), dtypes=[str(frame[c].dtype) for c in frame], kept=kept, dropped=dropped)


def audit(stage):
    count = verify(stage)
    frame = pd.read_pickle(stage/'train-frame.pkl')  # trusted, hash-bound retained artifact
    result = json.loads((stage/'result.json').read_text())
    assert frame.shape==(7413,800)
    cats = [c for c in frame if isinstance(frame[c].dtype,pd.CategoricalDtype)]
    assert len(cats)==85
    expected = independent_groups(frame)
    assert result['mapping']==expected
    assert result['rows']==7413 and result['input_columns']==800 and result['categorical_columns']==cats
    assert result['input_sha256']==sha(stage/'train-frame.pkl') and result['scan_seconds']<=60
    assert result['model_fits']==0 and result['targets_read']==False
    assert result['environment']['FEDOT_OPERATION_DEFAULTS_OVERLAY'] is None
    return dict(contract_passed=True, applicability_passed=bool(expected['dropped']),
                input_columns=800, retained_columns=len(expected['kept']), dropped=expected['dropped'],
                rows=7413, categorical_columns=85, verified_files=count, model_fits=0,
                quality_tested=False, input_sha256=result['input_sha256'], scan_seconds=result['scan_seconds'])


def run(stage):
    verify(stage)
    save(stage/'STARTED', dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    start = time.monotonic()
    frame = pd.read_pickle(stage/'train-frame.pkl')
    policy = TrainDuplicateFilter().fit(frame); output = policy.transform(frame)
    assert output.index.equals(frame.index) and output.equals(frame.loc[:,policy.kept])
    cats = [c for c in frame if isinstance(frame[c].dtype,pd.CategoricalDtype)]
    save(stage/'result.json', dict(mapping=policy.record(),rows=len(frame),input_columns=len(frame.columns),
         categorical_columns=cats,input_sha256=sha(stage/'train-frame.pkl'),scan_seconds=time.monotonic()-start,
         model_fits=0,targets_read=False,environment={k:os.environ.get(k) for k in ['PYTHONPATH','FEDOT_OPERATION_DEFAULTS_OVERLAY']}))
    result = audit(stage); result['stage_seconds'] = time.monotonic()-start
    assert result['stage_seconds']<=120
    save(stage/'independent-audit.json', result)
    save(stage/'COMPLETE', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['run','audit']); p.add_argument('--stage',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='audit': print(json.dumps(audit(a.stage),indent=2))
    else:
        try: run(a.stage)
        except BaseException as error: save(a.stage/'FAILED',dict(error=repr(error))); raise
