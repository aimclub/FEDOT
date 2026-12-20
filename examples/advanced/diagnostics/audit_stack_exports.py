"""Verify H59 exported D probabilities and produce H43-compatible label digests."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def audit(stage, pin):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(path):
        return json.loads(path.read_bytes())

    assert sha(stage/'manifest.json') == pin
    files = read(stage/'manifest.json')['files']
    assert len(files) == 1506
    for name, digest in files.items():
        assert sha(stage/name) == digest
    records = {}
    for marker in sorted(stage.glob('jobs/*/COMPLETE')):
        job = marker.parent
        task = read(job/'STARTED')['job']['task']
        path, = job.glob('results/*/scores/results.csv')
        assert sha(path) == read(marker)['score_sha']
        with path.open(newline='') as stream:
            row, = csv.DictReader(stream)
        assert row['task'] == ('numerai28_6' if task == 'numerai28.6' else task)
        assert int(row['fold']) == 0 and int(row['seed']) == 104729 and row['constraint'] == '1h8c'
        assert 0 < float(row['training_duration']) <= 3240 and 0 < float(row['duration']) <= 3600
        pred, = job.glob('results/*/predictions/**/predictions.csv')
        frame = pd.read_csv(pred, dtype={'truth': str, 'predictions': str}, keep_default_na=False)
        assert list(frame.columns[-2:]) == ['predictions', 'truth']
        classes = list(frame.columns[:-2])
        truth = pd.Index(classes).get_indexer(frame.truth)
        assert truth.min() >= 0 and np.array_equal(truth, np.load(job/'evidence/truth.npy'))
        with np.load(job/'evidence/predictions.npz') as data:
            matrix = data['D']
        err = float(np.max(np.abs(matrix-frame.iloc[:, :-2].to_numpy(dtype=float))))
        assert err < 1e-6 and np.array_equal(matrix.argmax(1), pd.Index(classes).get_indexer(frame.predictions))
        digest = hashlib.sha256(json.dumps(classes).encode()+truth.tobytes()).hexdigest()
        assert task not in records
        records[task] = dict(rows=len(truth), label_digest=digest, max_error=err, csv_sha=sha(pred))
    assert len(records) == read(stage/'QUEUE_FINISHED')['completed']
    return records


if __name__ == '__main__':
    assert __debug__
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2])))
