"""Separate read-only H72 auditor for short serialized mfeat-factors models."""
import gzip
import json
from pathlib import Path
import re

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split

from rate_evidence import SIZE_RULE, arms, base, inspect_rate
from run_rate_evidence import STAGE, ROOT, command, jobs, queue, reference
from stack_capacity import valid


def reconstruct(y, folder):
    cache = ROOT/'input/org/openml/www'
    ids = [int(line.split(',')[1]) for line in (cache/'tasks/12/datasplits.arff').read_text().splitlines()
           if line.startswith('TRAIN,') and line.endswith(',0,3')]
    raw = (cache/'datasets/12/dataset.arff').read_text()
    lines = re.split(r'(?im)^@data\s*$', raw, 1)[1].strip().splitlines()
    x = np.array([[float(z) for z in lines[i].split(',')[:-1]] for i in ids])
    assert x.shape == (1800, 216) and len(set(ids)) == 1800
    fit, val = train_test_split(np.arange(len(y)), test_size=1-.8, random_state=42, stratify=y)
    split = [base.fingerprint(x[ix], y[ix]) for ix in (fit, val)]
    assert split == json.loads((folder/'fast.json').read_text())['split']
    return x[val], dict(split=split, y=y[val])


def check_mfeat(folder, reference):
    """No external labels, predictions or scores enter the response table."""
    y = np.load(folder/'train.npy')
    k = len(np.unique(y))
    assert k >= 2 and np.array_equal(np.unique(y), np.arange(k))
    duration = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < duration <= 3240
    data, labels = reconstruct(y, folder)
    sources = {}
    if reference is not None:
        assert np.array_equal(y, np.load(reference/'train.npy'))
        sources['combined'] = reference, dict(SIZE_RULE(len(y))['schedule'], bagging_freq=1)
    for name, params in arms(len(y)).items():
        sources[name] = folder, params
    cells, missing = {}, []
    elapsed, control = 0., None
    for name, (path, expected) in sources.items():
        if (path/f'{name}-timeout.json').exists():
            assert name not in ('combined', 'lama') and not (path/f'{name}.json').exists()
            missing.append(name)
            continue
        rec = json.loads((path/f'{name}.json').read_text())
        assert rec['params'] == expected and rec['seed'] == base.SEED and rec['name'] == name
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324 and rec['seconds'] > 0
        if path == folder:
            elapsed += rec['seconds']
        fit, ev = rec['split']
        assert fit[0] > 0 and ev[0] > 0 and fit[0]+ev[0] == len(y)
        rounds = rec['rounds']
        with gzip.open(path/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            params, stats = inspect_rate(model.read(), expected, fit[0], rounds, k)
        params.pop('learning_rate')
        if control is None:
            control = rec['split'], params
        assert control == (rec['split'], params)
        key = 'multi_logloss' if k > 2 else 'binary_logloss'
        curve = json.loads((path/f'{name}-curve.json').read_text())['valid_0'][key]
        assert rounds <= len(curve) <= 100 and np.isfinite(curve).all() and min(curve) > 0
        assert not missing and k == 10 and len(y) == 1800
        assert rec['split'] == labels['split']
        with gzip.open(path/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            booster = lgb.Booster(model_str=model.read())
        assert booster.current_iteration() == rounds
        predictions = booster.predict(data, num_threads=8)
        valid(predictions, 360, 10)
        value = float(-np.log(predictions[np.arange(360), labels['y']]).mean())
        best = curve.index(min(curve))+1
        position = rounds
        if name in ('fast', 'high'):
            assert (rounds, best, len(curve)) == ((93, 98, 100) if name == 'fast' else (74, 93, 100))
            position = len(curve)
        else:
            assert best == rounds
        assert abs(value-curve[position-1]) < 1e-12
        stats.update(best_index=best, matched_index=position, replay_loss=value)
        cells[name] = dict(rate=expected.get('learning_rate', .1), retained=rounds, paid=len(curve),
                           loss=curve[position-1], seconds=rec['seconds'], **stats)
    assert elapsed <= duration
    return dict(n=len(y), leaves=arms(len(y))['lama']['num_leaves'], classes=k,
                split=control[0], cells=cells, missing=missing)


def audit(stage, host):
    count = queue.verify(stage)
    from rate_evidence import audit as check
    plan = json.loads((stage/'protocol.json').read_text())
    old = reference(stage, host)
    report = {}
    for job in jobs(plan, host):
        run = stage/'jobs'/queue.run_name(job)
        if not (run/'STARTED').exists():
            continue
        args = json.loads((run/'STARTED').read_text())['command']
        assert args == command(ROOT, stage, run, job)
        if (run/'FAILED').exists():
            report[job['task']] = dict(status='failed')
            continue
        if not (run/'COMPLETE').exists():
            continue
        process = json.loads((run/'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run/'COMPLETE').read_text())
        base = old/'jobs'/queue.run_name(dict(job, side='sampled'))
        inspect = check_mfeat if job['task'] == 'mfeat-factors' else check
        details = inspect(run/'evidence', base/'evidence')
        report[job['task']] = dict(status='valid', seconds=status['duration'], **details)
    if (stage/'QUEUE_FINISHED').exists():
        assert len(report) == len(jobs(plan, host))
    print(json.dumps(dict(verified=count, host=host, results=report), allow_nan=False))


if __name__ == '__main__':
    assert __debug__ and (STAGE/'QUEUE_FINISHED').exists()
    audit(STAGE, 'dysprosium')
