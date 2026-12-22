"""Verify the frozen H73 export against the actual AMLB CSV after the queue ends."""
import csv
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def verify_export(run, job, report):
    results, = run.glob('results/*/scores/results.csv')
    with results.open(newline='') as stream:
        row, = csv.DictReader(stream)
    assert row['task'] == ('numerai28_6' if job['task'] == 'numerai28.6' else job['task'])
    assert int(row['fold']) == job['fold'] and int(row['seed']) == 104732
    assert row['constraint'] == '1h8c' and 0 < float(row['training_duration']) <= 3240
    pred, = run.glob('results/*/predictions/**/predictions.csv')
    frame = pd.read_csv(pred, dtype={'truth': str, 'predictions': str}, keep_default_na=False)
    assert list(frame.columns[-2:]) == ['predictions', 'truth']
    classes = pd.Index(frame.columns[:-2])
    assert len(classes) == report['classes']
    truth = classes.get_indexer(frame.truth)
    assert truth.min() >= 0 and np.array_equal(truth, np.load(run / 'evidence/truth.npy'))
    with np.load(run / 'evidence/predictions.npz') as data:
        p = data['primary']
    assert np.max(np.abs(p - frame.iloc[:, :-2].to_numpy(dtype=float))) < 1e-6
    assert np.array_equal(p.argmax(1), classes.get_indexer(frame.predictions))
    metric = 'auc' if len(classes) == 2 else 'logloss'
    # AMLB uses sklearn's dtype-specific epsilon for logloss. Keep both
    # paired scores alongside the original fixed 1e-15 diagnostic convention.
    paired = {}
    for arm, raw in report['outer'].items():
        with np.load(run / 'evidence' / f'{arm}.npz') as data:
            q = data['p']
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            if arm == report['export']:
                assert np.array_equal(q, p)
            value = float(log_loss(truth, q, labels=np.arange(len(classes))))
            observed = q[np.arange(len(truth)), truth]
            eps = np.finfo(q.dtype).eps
            assert abs(value + np.log(np.clip(observed, eps, 1 - eps)).mean()) < 1e-10
            assert abs(raw['logloss'] + np.log(np.clip(observed, 1e-15, 1)).mean()) < 1e-10
            official = float(roc_auc_score(truth, q[:, 1])) if metric == 'auc' else value
            paired[arm] = dict(logloss=value, competition=1 - official if metric == 'auc' else official)
    score = paired[report['export']]['competition']
    expected = 1 - score if metric == 'auc' else score
    assert abs(float(row[metric]) - expected) < 1e-5
    return dict(rows=len(truth), metric=metric, score=float(row[metric]), paired=paired,
                label_sha=hashlib.sha256(json.dumps(list(classes)).encode() + truth.tobytes()).hexdigest())
