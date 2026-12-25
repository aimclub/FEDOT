"""H155 terminal shard audit, no model fitting or cross-shard comparison."""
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
        seed = 105155 + job['fold']
        assert job['seed'] == seed and f'--extra=seed={seed}' in args
        assert f'--extra=f._tuner_random_state={seed}' in args
        candidate = job['side'] == 'candidate'
        assert '--extra=f._evolution_h106=' + str(candidate).lower() in args
        assert '--extra=f._quantile_logit=false' in args
        assert '--extra=f.n_jobs=8' in args and evidence.is_file()
        events = [json.loads(l) for l in evidence.read_text().splitlines()]
        assert all(e['candidate'] == candidate for e in events)
        assert events[0]['status'] == 'installed'
        ends = [e for e in events if e['status'] == 'fit_end']
        assert len(ends) == 1 and len(ends[0]['operations']) > 0
        z['api_seconds'] = ends[0]['seconds']
        z['selected'] = ends[0]['selected']
        z['operations'] = ends[0]['operations']
        z['evolution'] = any(e['status'] == 'compose_end' for e in events)
        z['fallback'] = sum(e['status'] == 'complete' and not e['active'] for e in events)
        z['second'] = 0
        for e in events:
            if not e.get('active'):
                continue
            assert candidate and e['default']
            if e['status'] == 'complete':
                verify_choice(e)
                z['second'] += int(len(e['pilots']) == 2)
        assert candidate or not z['selected']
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
        assert z['operations'] and z['history'] and z['evolution']
        assert abs(z['score'] - z['reported']) < 1e-5, 'score mismatch'
        assert abs(z['loss'] - z['logloss']) < 1e-5, 'loss mismatch'
        z['status'] = 'valid'
    except Exception as e:
        z.update(status='review', reason=repr(e)[:120])
    return z


def verify_choice(e):
    from fedot.api.experimental.adaptive_lightgbm import leaf_limit, proposed_rate, should_compare
    assert e['leaves'] == leaf_limit(e['n'])
    trials = e['pilots']
    assert len(e['caps']) == 1+len(trials)
    assert 0 < e['budget'] <= 324
    assert all(0 < cap <= e['budget'] and (e['k'] < 100 or cap <= 81) for cap in e['caps'])
    rate = proposed_rate(e['n'], e['k'])
    expected = [.1] + ([rate] if should_compare(rate, trials[0]['rounds']) else [])
    assert [t['rate'] for t in trials] == expected
    assert all(1 <= t['rounds'] <= t['evaluated'] <= 100 and np.isfinite(t['loss']) and t['loss'] >= 0
               for t in trials)
    best = min(trials, key=lambda x: x['loss'])
    assert (e['rate'], e['horizon']) == (best['rate'], best['rounds'])
    assert 1 <= e['rounds'] <= e['horizon']


def collect(stage, host, pin):
    assert digest(stage/'manifest.json') == pin
    for name, value in read(stage/'manifest.json')['files'].items():
        assert digest(stage/name) == value, name
    from run_h155 import command, jobs, run_name
    assert (stage/'QUEUE_FINISHED').exists()
    planned = jobs(read(stage/'protocol.json'), host)
    assert {d.name for d in (stage/'jobs').iterdir()} == {run_name(j) for j in planned}
    rows = []
    for job in planned:
        run = stage/'jobs'/run_name(job)
        started = read(run/'STARTED')
        assert started['job'] == job and started['command'] == command(stage.parents[2], stage, run, job)
        assert (run/'FAILED').exists() != (run/'COMPLETE').exists()
        from run_h155 import scratch
        assert not (scratch(stage, host)/'jobs'/run.name/'cache').exists() and (run/'CACHE_REMOVED').exists()
        assert read(run/'CACHE_REMOVED')['files'] == len(read(run/'cache-inventory.json'))
        try:
            row = audit(run, job)
        except Exception as exc:
            row = dict(job=run.name, status='review', reason=type(exc).__name__)
        rows.append(dict(row, **job))
    return dict(host=host, manifest=pin, records=rows)


if __name__ == '__main__':
    folder = Path.cwd()
    report = collect(folder, sys.argv[1], sys.argv[2])
    with (folder/'terminal-audit.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
