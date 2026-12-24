"""H118. Audit H116 without requiring a selection score on a native-only arm."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import audit_integrated_h106 as original
from run_integrated_h106 import queue

training = original.training


def interrupted(folder, name, seed):
    y = np.load(folder/'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    rec = original.read(folder/f'{name}.json')
    assert rec['classes'] == list(range(k))
    cap, seconds = rec['timing']
    assert 0 < seconds <= cap == 324
    fit, val = rec['split']
    assert fit[0] + val[0] == len(y) and min(fit[0], val[0]) > 0
    values = rec['curve']['valid_0']['binary_logloss' if k == 2 else 'multi_logloss']
    rounds = rec['rounds']
    assert 2 <= rounds <= 100 and rounds == len(values)+1
    assert min(values) >= 0 and np.isfinite(values).all()
    candidate = name == 'initial'
    leaves = original.arms(len(y))['combined']['num_leaves'] if candidate else 31
    with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
        original.inspect(model.read(), k, fit[0], rounds, leaves, .1, candidate)
    return dict(n=len(y), k=k, seed=seed, rate=.1, pilots=1, retained=rounds, final=rounds,
                evaluated=rounds, logged=len(values), train_sha=queue.sha(folder/'train.npy'),
                split=rec['split'], fit=seconds, model_sha=queue.sha(folder/f'{name}.txt.gz'))


def check(folder, candidate, seed):
    if not candidate:
        rec = original.read(folder/'native.json')
        values = next(iter(rec['curve']['valid_0'].values()))
        if rec['rounds'] == len(values)+1:
            row = interrupted(folder, 'native', seed)
            s = original.read(folder/'training.json')
            assert s['candidate'] is False and s['order'] == ['native'] and s['selected'] == .1
            assert row['fit'] <= s['seconds'] <= 3240 and s['seed'] == seed
            return dict(row, train=s['seconds'])
    return training(folder, candidate, seed)


def audit(stage, host):
    with patch.object(original, 'training', check):
        report = original.audit(stage, host)
    for r in report['records']:
        if r['status'] != 'failed':
            continue
        path = stage/'jobs'/queue.run_name(r)
        error = original.read(path/'FAILED')['error']
        if r['side'] == 'candidate' and 'H106 requires a valid FEDOT stopping split' in error:
            folder = path/'evidence'
            assert not (folder/'proposal.json').exists() and not (folder/'refit.json').exists()
            r['partial'] = interrupted(folder, 'initial', r['seed'])
    return report


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
