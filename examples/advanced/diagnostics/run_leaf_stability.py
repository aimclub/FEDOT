"""Match H76 and H77 against the H73 control on each task and fold."""
import json
from pathlib import Path
import sys

from run_rate_transfer import BASE_COMMAND, BoundedQueue, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
TASKS = {'Robert', 'Volkert', 'Fashion-MNIST', 'Helena', 'mfeat-factors'}


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H76' and plan['secondary'] == 'H77'
    assert plan['folds'] == [1, 2, 4, 5, 6, 7, 8, 9] and plan['seed'] == 104732
    assert len(plan['tasks']) == 5 and {t['name'] for t in plan['tasks']} == TASKS
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='stability', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = BASE_COMMAND(root, stage, run, job)
    args = [s.replace('fedot.h43.', 'fedot.h76.') for s in args if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}']


def reference(stage, host):
    old = stage.with_name('rate-transfer-20261222')
    plan = json.loads((stage / 'protocol.json').read_text())
    assert queue.sha(old / 'manifest.json') == plan['h73_manifests'][queue.HOSTS.index(host)]
    assert (old / 'QUEUE_FINISHED').exists() and queue.verify(old) == 1533
    previous = json.loads((old / 'protocol.json').read_text())
    assert all(t in previous['tasks'] for t in plan['tasks'])
    for job in jobs(plan, host):
        run = old / 'jobs' / queue.run_name(dict(job, side='transfer'))
        assert (run / 'COMPLETE').exists() and not (run / 'FAILED').exists()
    return old


def audit(stage, host):
    count = queue.verify(stage)
    old = reference(stage, host)
    from leaf_stability import audit as check
    plan = json.loads((stage / 'protocol.json').read_text())
    rows = []
    for job in jobs(plan, host):
        run = stage / 'jobs' / queue.run_name(job)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(ROOT, stage, run, job)
        if (run / 'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        base = old / 'jobs' / queue.run_name(dict(job, side='transfer'))
        details = check(run / 'evidence', base / 'evidence')
        assert details['classes'] >= 10
        rows.append(dict(job=job, status='valid', seconds=status['duration'], **details))
    return dict(verified=count, host=host, results=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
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
        assert (STAGE / 'QUEUE_FINISHED').exists()
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
