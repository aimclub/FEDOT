"""Only admit missing H99/H100 fits. Preserve all H73 and H84 evidence."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_rate_transfer as original
from run_rate_transfer import BoundedQueue, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]


def all_cases(plan, host):
    from full_policy_transfer import route
    assert (plan['hypothesis'], plan['secondary']) == ('H99', 'H100')
    assert plan['outer_descriptive_only'] and plan['job_count'] == 158
    for j in original.jobs(dict(plan, hypothesis='H73', secondary='H74'), host):
        evidence = plan['evidence'][j['task']][str(j['fold'])]
        yield dict(j, side='policy', mode=route(*evidence))


def jobs(plan, host):
    return [j for mode in ('joint', 'fixed') for j in all_cases(plan, host) if j['mode'] == mode]


def source(stage, job, full=False):
    ref = dict(job, side='alltrain' if full else 'transfer')
    name = 'full-train-transfer-20261222' if full else 'rate-transfer-20261222'
    return stage.with_name(name) / 'jobs' / queue.run_name(ref)


def command(root, stage, run, job):
    args = [s.replace('fedot.h73.', 'fedot.h99.') for s in original.command(root, stage, run, job)]
    return args + [f'--extra=f._stopping_pilot={source(stage, job)/"evidence"}',
                   f"--extra=f._policy_mode={job['mode']}"]


def reference(stage, host):
    from full_policy_transfer import spec
    import numpy as np
    plan = json.loads((stage / 'protocol.json').read_text())
    for name, key, count in [('rate-transfer', 'h73', 1533), ('full-train-transfer', 'h84', 1550)]:
        path = stage.with_name(name + '-20261222')
        assert queue.sha(path / 'manifest.json') == plan[key + '_manifests'][queue.HOSTS.index(host)]
        assert (path / 'QUEUE_FINISHED').exists() and queue.verify(path) == count
        old = json.loads((path / 'protocol.json').read_text())
        assert all(old[k] == plan[k] for k in ('tasks', 'seed', 'thresholds', 'leaves', 'folds'))
    for job in all_cases(plan, host):
        pilot, full = source(stage, job), source(stage, job, True)
        for path in (pilot, full):
            assert (path / 'COMPLETE').exists() and not (path / 'FAILED').exists()
        evidence = spec(np.load(full / 'evidence/train.npy'), pilot / 'evidence')
        assert evidence == plan['evidence'][job['task']][str(job['fold'])]
        params = json.loads((full / 'evidence/combined.json').read_text())['params']
        assert params['n_estimators'] == evidence[-1] and params['use_eval_set'] is False
    return plan


def audit(stage, host):
    count = queue.verify(stage)
    from audit_transfer_export import verify_export
    from full_policy_transfer import audit as check
    assert (stage / 'QUEUE_FINISHED').exists()
    plan = reference(stage, host)
    rows = []
    for job in all_cases(plan, host):
        run = stage / 'jobs' / queue.run_name(job)
        if job['mode'] in ('shared', 'paid'):
            assert not run.exists()
            rows.append(dict(job=job, status='reuse'))
            continue
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(ROOT, stage, run, job)
        if (run / 'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        details = check(run / 'evidence', source(stage, job) / 'evidence',
                        source(stage, job, True) / 'evidence', job['mode'])
        exported = verify_export(run, job, details)
        rows.append(dict(job=job, status='valid', seconds=status['duration'], amlb_export=exported, **details))
    return dict(host=host, verified=count, results=rows)


def smoke_test(folder):
    import frameworks.FEDOT as framework
    parent = framework.run_fedot_tabular
    ref = STAGE.with_name('rate-transfer-20261222') / 'preflight/t2/smoke'

    def run(dataset, config):
        config.framework_params.update(_stopping_pilot=str(ref), _policy_mode='smoke')
        return parent(dataset, config)

    with patch.object(framework, 'run_fedot_tabular', run):
        smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE / 'STARTED').exists()
        reference(STAGE, arg)
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        smoke_test(Path(arg))
    else:
        raise ValueError(action)
