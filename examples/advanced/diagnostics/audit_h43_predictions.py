"""Read-only post-run check. Pass stage paths and pinned manifest hashes in order."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run, job):
    z = dict(job=run.name, active=0, fallback=0, op_errors=0, fits=0)
    evidence = run / 'evidence/operations.jsonl'
    if evidence.exists():
        for line in evidence.open():
            e = json.loads(line)
            z['active'] += int(e['status'] == 'complete' and e.get('active', False))
            z['fits'] += int(e['status'] == 'complete')
            z['fallback'] += int(e['status'] == 'original_fallback')
            z['op_errors'] += int(e['status'] == 'failed')
    if not (run / 'COMPLETE').exists():
        z['status'] = 'failed' if (run / 'FAILED').exists() else 'prelaunch'
        if (run / 'process.json').exists():
            p = read(run / 'process.json')
            z['reason'] = 'timeout' if p['timed_out'] else read(run / 'FAILED')['error'][:70]
            if 'CalledProcessError' in z['reason']:
                with (run / 'run.log').open('rb') as f:
                    f.seek(max(0, f.seek(0, 2) - 65536))
                    if b'exit status 137' in f.read():
                        z['reason'] = 'child exit 137'
        return z
    try:
        start = read(run / 'STARTED')
        args = start['command']
        seed = 104729 + job['fold']
        assert job['seed'] == seed and f'--extra=seed={seed}' in args
        assert f'--extra=f._tuner_random_state={seed}' in args
        candidate = job['side'] == 'candidate'
        assert '--extra=f._quantile_logit=' + str(candidate).lower() in args
        assert '--extra=f.n_jobs=8' in args and evidence.exists() == candidate
        proc = read(run / 'process.json')
        assert not proc['timed_out'] and proc['exit_code'] == 0
        score, = run.glob('results/*/scores/results.csv')
        assert digest(score) == read(run / 'COMPLETE')['score_sha']
        row, = csv.DictReader(score.open())
        expected = 'numerai28_6' if job['task'] == 'numerai28.6' else job['task']
        assert row['task'] == expected and int(row['fold']) == job['fold']
        assert int(row['seed']) == seed and row['constraint'] == '1h8c' and not row['info']
        z.update(metric=row['metric'], duration=float(row['duration']), train=float(row['training_duration']),
                 reported=float(row['result']), logloss=float(row['logloss']))
        assert 0 <= z['duration'] <= 3600 and 0 <= z['train'] <= 3600
        pred, = run.glob('results/*/predictions/**/predictions.csv')
        frame = pd.read_csv(pred, dtype={'truth': str, 'predictions': str}, keep_default_na=False)
        classes = list(frame.columns[:-2])
        assert list(frame.columns[-2:]) == ['predictions', 'truth']
        prob = frame.iloc[:, :-2].to_numpy(dtype=float)
        assert np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
        assert np.max(abs(prob.sum(axis=1)-1)) < 1e-5, 'probability sum'
        truth = pd.Index(classes).get_indexer(frame.truth)
        assert truth.min() >= 0 and len(set(truth)) == len(classes), 'class mismatch'
        z['rows'] = len(truth)
        z['label_digest'] = hashlib.sha256(json.dumps(classes).encode()+truth.tobytes()).hexdigest()
        eps = np.finfo(np.float64).eps
        z['loss'] = float(-np.log(np.clip(prob[np.arange(len(truth)), truth], eps, 1-eps)).mean())
        z['score'] = float(roc_auc_score(truth, prob[:, 1])) if row['metric'] == 'auc' else -z['loss']
        with (run / 'run.log').open('rb') as f:
            f.seek(max(0, f.seek(0, 2)-262144))
            nodes = re.findall(rb"Final pipeline: .*?'nodes': \[([^\]]*)", f.read())
        z['graph'] = nodes[-1].decode() if nodes else ''
        z['history'] = any(run.glob('results/*/info/**/history.json'))
        assert abs(z['score'] - z['reported']) < 1e-5, 'score mismatch'
        assert abs(z['loss'] - z['logloss']) < 1e-5, 'loss mismatch'
        z['status'] = 'valid'
    except Exception as e:
        z.update(status='review', reason=repr(e)[:120])
    return z


def collect(stages, hashes):
    for stage, expected in zip(stages, hashes, strict=True):
        assert digest(stage / 'manifest.json') == expected
        for name, value in read(stage / 'manifest.json')['files'].items():
            assert digest(stage / name) == value, name
    data = {}
    for stage in stages:
        for run in sorted((stage / 'jobs').iterdir()):
            assert run.name not in data
            data[run.name] = audit(run, read(run / 'STARTED')['job'])
    assert len(data) == 260
    return list(data.values())


if __name__ == '__main__':
    print(json.dumps(collect(list(map(Path, sys.argv[1::2])), sys.argv[2::2]), allow_nan=False))
