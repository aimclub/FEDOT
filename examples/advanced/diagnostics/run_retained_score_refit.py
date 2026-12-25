"""H121. Read-only validation of both inputs, then at most one all-row fit."""
import gzip
import json
import sys
from pathlib import Path

import audit_integrated_h106 as base
from audit_stopped_pilot import interrupted
from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue

PILOTS = ['integrated-h106-20261225', 'continue-stopped-pilot-20261225']


def jobs(plan, host):
    assert plan['hypothesis'] == 'H121' and host == 'dysprosium'
    assert set(plan['folds']) <= set(range(10)) and len(plan['folds']) == len(set(plan['folds']))
    return [dict(task='Dionis', suite='large', seed=104916+f, side='endpoint', fold=f)
            for f in plan['folds']]


def sources(job):
    return [STAGE.with_name(stage)/'jobs'/queue.run_name(dict(job, side=side))
            for stage, side in zip(PILOTS, ['candidate', 'continue'])]


def reference(host):
    plan = base.read(STAGE/'protocol.json')
    for stage, pin, size in zip(PILOTS, plan['pins'], [1544, 1547]):
        path = STAGE.with_name(stage)
        assert (path/'QUEUE_FINISHED').exists() and queue.sha(path/'manifest.json') == pin
        assert queue.verify(path) == size
    a = base.read(STAGE.with_name(PILOTS[1])/'protocol.json')
    for j in jobs(plan, host):
        first, second = sources(j)
        fold = str(j['fold'])
        for root, mapping in [(first, a['prior'][fold]), (second, plan['prior'][fold])]:
            for key, sha in mapping.items():
                assert queue.sha(root/key) == sha
            assert (root/'FAILED').exists() and not (root/'evidence/refit.json').exists()
        assert 'assert abs(previous-log[-1])' in (second/'run.log').read_text(errors='replace')
        assert base.read(second/'STARTED')['job'] == dict(j, side='continue')
        initial = interrupted(first/'evidence', 'initial', j['seed'])
        proposal = base.read(second/'evidence/proposal.json')
        assert proposal['split'] == initial['split'] and initial['k'] == 355
        assert 0 < proposal['seconds'] <= proposal['cap'] == 324
        assert proposal['params']['fit_time_limit'] == 81.
        with gzip.open(second/'evidence/proposal.txt.gz', 'rt', encoding='utf8') as model:
            base.inspect(model.read(), 355, initial['split'][0][0], proposal['rounds'], 244, .075, True)
    return plan


class ValidatedQueue(Limited):
    def __iter__(self):
        for j in super().__iter__():
            if next((STAGE/'jobs').glob('*/FAILED'), None) is not None:
                raise RuntimeError('Stop after a failed continuation')
            yield j


def command(root, stage, run, job):
    first, second = sources(job)
    args = [s.replace('fedot.h116.', 'fedot.h121.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f'--extra=f._prior_pilot={first/"evidence"}', f'--extra=f._second_pilot={second/"evidence"}']


def check(folder, prior, seed):
    import numpy as np
    first, second = prior
    a = base.read(first/'evidence/initial.json')
    b = base.read(second/'evidence/proposal.json')
    chosen, final = base.read(folder/'choice.json'), base.read(folder/'refit.json')
    verified = base.read(folder/'validation.json')
    assert base.read(folder/'split.json') == a['split'] == b['split']
    n = sum(p[0] for p in a['split'])
    k = len(a['classes'])
    history = a['curve']['valid_0']['multi_logloss']
    with np.load(folder/'holdout.npz') as data:
        assert len(data['y']) == a['split'][1][0] and np.array_equal(np.unique(data['y']), np.arange(k))
        for key in ['initial', 'proposal', 'previous']:
            values = data[key]
            assert values.shape == data['y'].shape and np.isfinite(values).all()
            assert values.min() >= 0 and values.max() <= 1
            epsilon = float(np.float32(1e-15))
            clipped = float(-np.log(np.clip(values, epsilon, 1.)).mean())
            assert abs(verified[key]['clipped']-clipped) <= 1e-12
            assert verified[key]['below'] == int((values < epsilon).sum())
            if values.min() > 0:
                assert abs(verified[key]['raw']+np.log(values).mean()) <= 1e-12
    assert abs(verified['previous']['clipped']-history[-1]) <= 1e-8
    assert abs(verified['proposal']['clipped']-b['score']) <= 1e-8
    rate, budget = (.075, b['rounds']) if b['score'] < verified['initial']['clipped'] else (.1, a['rounds'])
    prior_cost = sum(base.read(p/'process.json')['seconds'] for p in prior)
    assert chosen == dict(rate=rate, horizon=budget, prior=prior_cost, seed=seed)
    assert len(final['calls']) == 1 and final['calls'][0][0] == n
    assert final['params']['use_eval_set'] is False and final['params']['fit_time_limit'] == 81.
    assert 0 < final['seconds'] <= 324
    with gzip.open(folder/'refit.txt.gz', 'rt', encoding='utf8') as stream:
        base.inspect(stream.read(), k, n, final['rounds'], 244, rate, True, budget)
    train = base.read(folder/'duration.json')['train']
    assert train >= final['seconds'] and prior_cost+train <= 3240
    return dict(train=train, k=k, prior=prior_cost, rate=rate, horizon=budget, actual=final['rounds'],
                initial=a['rounds'], proposal=b['rounds'], split=a['split'], endpoint=verified,
                train_sha=queue.sha(first/'evidence/train.npy'), logged=history[-1])


def audit(host):
    count = queue.verify(STAGE)
    plan = reference(host)
    assert (STAGE/'QUEUE_FINISHED').exists()
    rows = []
    for j in jobs(plan, host):
        run = STAGE/'jobs'/queue.run_name(j)
        start = base.read(run/'STARTED')
        assert start['job'] == j and start['command'] == command(ROOT, STAGE, run, j)
        if (run/'FAILED').exists():
            rows.append(dict(job=j, status='failed'))
            continue
        process = base.read(run/'process.json')
        assert not process['timed_out'] and process['exit_code'] == 0
        status = queue.validate(run)
        assert status == base.read(run/'COMPLETE')
        rec = check(run/'evidence', sources(j), j['seed'])
        assert rec['prior']+process['seconds'] <= 3900 and rec['prior']+status['duration'] <= 3600
        rows.append(dict(job=j, status='valid', duration=status['duration'], wall=process['seconds'],
                         **rec, **base.export(run, j, rec)))
    return dict(host=host, verified=count, manifest=queue.sha(STAGE/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert not (STAGE/'STARTED').exists()
        reference(arg)
        queue.jobs = lambda plan, host: ValidatedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(arg), allow_nan=False))
    else:
        raise ValueError(action)
