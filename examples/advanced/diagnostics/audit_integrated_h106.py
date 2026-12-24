"""Independent read-only H116 verification from curves, boosters and AMLB exports."""
import csv
import gzip
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

import run_integrated_h106 as runner
from rate_transfer import arms
from stack_capacity import valid


def read(path):
    return json.loads(path.read_text())


def inspect(text, k, rows, rounds, leaves, rate, sampled, horizon=None):
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    for key, value in dict(num_threads=8, num_leaves=leaves, min_data_in_leaf=20,
                           max_depth=-1, extra_trees=0, learning_rate=rate, bagging_freq=int(sampled),
                           bagging_fraction=.85, num_iterations=horizon or 100,
                           early_stopping_round=0 if horizon else 30).items():
        assert float(params[key]) == value, (key, params[key], value)
    assert 1 <= rounds <= (horizon or 100)
    trees = rounds*(1 if k == 2 else k)
    assert list(map(int, re.findall(r'^Tree=(\d+)$', text, re.M))) == list(range(trees))
    counts = list(map(int, re.findall(r'^num_leaves=(\d+)$', text, re.M)))
    roots = list(map(int, re.findall(r'^internal_count=(\d+)', text, re.M)))
    assert len(counts) == trees and 1 <= min(counts) <= max(counts) <= leaves
    assert len(roots) == sum(c > 1 for c in counts)
    assert all((0 < r <= rows if sampled else r == rows) for r in roots)
    if sampled and roots:
        assert min(roots) < rows


def training(folder, candidate, seed):
    train = np.load(folder/'train.npy')
    n, k = len(train), len(np.unique(train))
    assert np.array_equal(np.unique(train), np.arange(k))
    summary = read(folder/'training.json')
    assert summary['candidate'] == candidate and summary['seed'] == seed
    config = arms(n)
    leaves = config['combined']['num_leaves'] if candidate else 31
    proposal = config.get('frozen', {}).get('learning_rate', .1)
    if k >= 10:
        proposal = min(proposal, .1)
    examined, elapsed = [], []

    def step(name, rate, horizon=None):
        examined.append(name)
        rec = read(folder/f'{name}.json')
        assert rec['classes'] == list(range(k))
        cap, duration = rec['timing']
        assert 0 < duration <= cap <= 324
        elapsed.append(duration)
        fit, ev = rec['split']
        assert 0 < fit[0] <= n and fit[0]+ev[0] == n
        it = rec['rounds']
        with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as stream:
            inspect(stream.read(), k, fit[0], it, leaves, rate, candidate, horizon)
        if horizon:
            assert ev == [0, None] and not rec['curve']
            return it
        assert ev[0] > 0
        curve = rec['curve']['valid_0']['binary_logloss' if k == 2 else 'multi_logloss']
        assert it <= len(curve) <= 100 and np.isfinite(curve).all() and min(curve) >= 0
        return rec['split'], it, curve[it-1], len(curve)

    split, best, loss, paid = step('initial' if candidate else 'native', .1)
    rate = .1
    if candidate:
        if (proposal > .1 and best == 100) or (proposal < .1 and best < 100):
            other, retained, alt, cost = step('proposal', proposal)
            assert other == split
            paid += cost
            if alt < loss:
                rate, best = proposal, retained
        actual = step('refit', rate, best)
    else:
        actual = best
    assert examined == summary['order'] and rate == summary['selected']
    assert sum(elapsed) <= summary['seconds'] <= 3240
    return dict(n=n, k=k, seed=seed, rate=rate, pilots=len(examined)-int(candidate), retained=best,
                final=actual, evaluated=paid, train_sha=runner.queue.sha(folder/'train.npy'),
                split=split, train=summary['seconds'], fit=sum(elapsed))


def export(run, job, report):
    scores, = run.glob('results/*/scores/results.csv')
    with scores.open(newline='') as stream:
        row, = csv.DictReader(stream)
    assert row['task'] == job['task'].replace('.', '_') and row['constraint'] == '1h8c'
    assert int(row['fold']) == job['fold'] and int(row['seed']) == job['seed']
    assert abs(float(row['training_duration'])-report['train']) <= .1
    pred, = run.glob('results/*/predictions/**/predictions.csv')
    df = pd.read_csv(pred, dtype={'truth': str, 'predictions': str}, keep_default_na=False)
    classes = pd.Index(df.columns[:-2])
    assert len(classes) == report['k'] and list(df.columns[-2:]) == ['predictions', 'truth']
    y = classes.get_indexer(df.truth)
    assert y.min() >= 0 and np.array_equal(y, np.load(run/'evidence/truth.npy'))
    with np.load(run/'evidence/predictions.npz') as data:
        assert np.array_equal(data['idx'], np.arange(len(y)))
        p = valid(data['primary'], len(y), len(classes))
    assert np.max(np.abs(p-df.iloc[:, :-2].to_numpy(dtype=float))) < 1e-6
    assert np.array_equal(p.argmax(1), classes.get_indexer(df.predictions))
    loss = float(log_loss(y, p, labels=np.arange(len(classes))))
    metric = 'auc' if len(classes) == 2 else 'logloss'
    value = float(roc_auc_score(y, p[:, 1])) if metric == 'auc' else loss
    assert abs(float(row[metric])-value) < 1e-5
    return dict(rows=len(y), metric=metric, score=value, logloss=loss,
                label_sha=hashlib.sha256(json.dumps(list(classes)).encode()+y.tobytes()).hexdigest())


def audit(stage, host):
    q = runner.queue
    count = q.verify(stage)
    plan = read(stage/'protocol.json')
    assert (stage/'QUEUE_FINISHED').exists() or (stage/'QUEUE_FAILED').exists()
    table = []
    for job in runner.jobs(plan, host):
        run = stage/'jobs'/q.run_name(job)
        record = dict(job, status='unstarted')
        table.append(record)
        if not (run/'STARTED').exists():
            assert (stage/'QUEUE_FAILED').exists()
            continue
        start = read(run/'STARTED')
        assert start['job'] == job and start['command'] == runner.command(stage.parents[2], stage, run, job)
        assert start['utc'] < runner.CUTOFF
        proc = read(run/'process.json')
        record.update(wall=proc['seconds'])
        if (run/'FAILED').exists():
            assert not (run/'COMPLETE').exists()
            record.update(status='failed')
            continue
        assert proc['exit_code'] == 0 and not proc['timed_out'] and proc['seconds'] <= 3900
        assert q.validate(run) == read(run/'COMPLETE')
        result = training(run/'evidence', job['side'] == 'candidate', job['seed'])
        record.update(status='valid', duration=read(run/'COMPLETE')['duration'], **result)
        record.update(export(run, job, result))
    for a, b in zip(table[::2], table[1::2]):
        if a['status'] == b['status'] == 'valid':
            for field in ('task', 'fold', 'seed', 'split', 'train_sha', 'label_sha', 'metric', 'k', 'n', 'rows'):
                assert a[field] == b[field], (field, a['task'], a['fold'])
    return dict(host=host, verified=count, manifest=q.sha(stage/'manifest.json'), records=table)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(audit(runner.STAGE, sys.argv[1]), allow_nan=False))
