"""H119. Run only actions missing after one interrupted H116 pilot."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import audit_integrated_h106 as base
from audit_stopped_pilot import interrupted
from run_integrated_h106 import Limited, ROOT, STAGE, command as previous, queue

OLD = STAGE.with_name('integrated-h106-20261225')


def jobs(plan, host):
    assert plan['hypothesis'] == 'H119' and host == 'dysprosium'
    assert len(set(plan['folds'])) == len(plan['folds']) and set(plan['folds']) <= set(range(10))
    return [dict(task='Dionis', suite='large', seed=104916+f, side='continue', fold=f)
            for f in plan['folds']]


def source(j):
    return OLD/'jobs'/queue.run_name(dict(j, side='candidate'))


def reference(host):
    plan = base.read(STAGE/'protocol.json')
    assert (OLD/'QUEUE_FINISHED').exists() and queue.sha(OLD/'manifest.json') == plan['h116']
    assert queue.verify(OLD) == 1544
    for j in jobs(plan, host):
        prior = source(j)
        assert base.read(prior/'STARTED')['job'] == dict(j, side='candidate')
        assert 'H106 requires a valid FEDOT stopping split' in base.read(prior/'FAILED')['error']
        assert not (prior/'COMPLETE').exists()
        folder = prior/'evidence'
        assert set(p.name for p in folder.iterdir()) == {'initial.json', 'initial.txt.gz', 'train.npy'}
        for key, sha in plan['prior'][str(j['fold'])].items():
            assert queue.sha(prior/key) == sha
        evidence = interrupted(folder, 'initial', j['seed'])
        assert evidence['k'] == 355 and evidence['retained'] < 100
        assert base.arms(evidence['n'])['frozen']['learning_rate'] == .075
    return plan


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h119.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f'--extra=f._prior_pilot={source(job)/"evidence"}']


def check(folder, old, seed):
    import gzip
    import numpy as np
    from stack_capacity import valid
    initial = interrupted(old, 'initial', seed)
    k = initial['k']
    select = base.read(folder/'selection.json')
    first = base.read(old/'initial.json')
    second = base.read(folder/'proposal.json')
    final = base.read(folder/'refit.json')
    duration = base.read(folder/'duration.json')
    prior = base.read(old.parent/'process.json')['seconds']
    assert select['seed'] == seed and select['prior_process'] == prior
    assert prior + duration['train'] <= 3240 and duration['train'] >= second['seconds'] + final['seconds']
    assert first['split'] == second['split'] and final['split'][1] == [0, None]
    assert final['split'][0][0] == initial['n']
    metric = 'multi_logloss' if k > 2 else 'binary_logloss'
    log = first['curve']['valid_0'][metric]
    assert abs(select['previous']-log[-1]) <= 1e-8
    values = second['curve']['valid_0'][metric]
    assert 1 <= len(values) <= second['evaluated'] <= min(100, len(values)+1)
    assert np.isfinite(values).all() and second['evaluated'] == max(second['rounds'], len(values))
    if second['rounds'] <= len(values):
        assert second['score'] == values[second['rounds']-1]
    y = np.load(folder/'validation-y.npy')
    assert len(y) == first['split'][1][0] and np.array_equal(np.unique(y), np.arange(k))
    losses = {}
    for key in ['initial', 'proposal']:
        p = valid(np.load(folder/f'{key}-validation.npy', mmap_mode='r'), len(y), k)
        losses[key] = float(-np.log(p[np.arange(len(y)), y]).mean())
        assert abs(losses[key]-select['losses'][key]) < 1e-12
    assert abs(second['score']-losses['proposal']) <= 1e-8
    chosen = second['score'] < losses['initial']
    rate, budget = (.075, second['rounds']) if chosen else (.1, first['rounds'])
    assert rate == select['rate'] and budget == select['horizon'] and not final['curve']
    leaves = base.arms(initial['n'])['combined']['num_leaves']
    for name, rec, step, horizon in [('proposal', second, .075, None), ('refit', final, rate, budget)]:
        assert 0 < rec['seconds'] <= rec['cap'] <= 324
        if k >= 100:
            assert rec['params']['fit_time_limit'] == rec['cap']*.25
        with gzip.open(folder/f'{name}.txt.gz', 'rt', encoding='utf8') as model:
            base.inspect(model.read(), k, rec['split'][0][0], rec['rounds'], leaves, step, True, horizon)
    return dict(k=k, train=duration['train'], prior=prior, rate=rate, horizon=budget,
                actual=final['rounds'], initial=initial['retained'], proposal=second['rounds'],
                split=initial['split'], train_sha=initial['train_sha'])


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
        rec = check(run/'evidence', source(j)/'evidence', j['seed'])
        assert rec['prior']+process['seconds'] <= 3900 and rec['prior']+status['duration'] <= 3600
        rows.append(dict(job=j, status='valid', duration=status['duration'], wall=process['seconds'],
                         **rec, **base.export(run, j, rec)))
    return dict(host=host, verified=count, manifest=queue.sha(STAGE/'manifest.json'), records=rows)


def smoke(folder, old):
    import frameworks.FEDOT as framework
    import run_rate_evidence
    original = framework.run_fedot_tabular
    def invoke(data, config):
        config.seed = 104916
        config.framework_params['_prior_pilot'] = str(old)
        return original(data, config)
    with patch.object(framework, 'run_fedot_tabular', invoke):
        run_rate_evidence.smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg, *rest = sys.argv[1:]
    if action == 'run':
        assert not (STAGE/'STARTED').exists()
        reference(arg)
        queue.jobs = lambda plan, host: Limited(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(arg), allow_nan=False))
    elif action == 'smoke':
        smoke(Path(arg), Path(rest[0]))
    else:
        raise ValueError(action)
