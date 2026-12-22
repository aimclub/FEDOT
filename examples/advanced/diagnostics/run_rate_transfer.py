"""H73/H74 paired queue. One AMLB job per task and fold."""
import json
from pathlib import Path
import sys
import time

from run_rate_evidence import BASE_COMMAND, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
FOLDS = [0, 1, 2, 4, 5, 6, 7, 8, 9]


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H73' and plan['secondary'] == 'H74'
    assert plan['folds'] == FOLDS and plan['seed'] == 104732 and plan['constraint'] == '1h8c'
    assert len(plan['tasks']) == len({t['openml_task_id'] for t in plan['tasks']}) == 38
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='transfer', seed=104732)
            for f in FOLDS for t in plan['tasks'] if t['host'] == host]


class BoundedQueue(list):
    def __iter__(self):
        for job in super().__iter__():
            if time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) >= '2026-12-23T08:55:00Z':
                raise TimeoutError('No room for another full job before the campaign deadline')
            yield job


def command(root, stage, run, job):
    args = BASE_COMMAND(root, stage, run, job)
    args = [s.replace('fedot.h43.', 'fedot.h73.') for s in args if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}']


def audit(stage, host, fold, outer):
    count = queue.verify(stage)
    from rate_transfer import audit as check
    plan = json.loads((stage / 'protocol.json').read_text())
    assert fold in FOLDS
    if outer:
        assert (stage / 'QUEUE_FINISHED').exists()
    report = {}
    for job in jobs(plan, host):
        if job['fold'] != fold:
            continue
        run = stage / 'jobs' / queue.run_name(job)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(ROOT, stage, run, job)
        if (run / 'FAILED').exists():
            report[job['task']] = dict(status='failed')
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        details = check(run / 'evidence', outer=outer)
        report[job['task']] = dict(status='valid', seconds=status['duration'], **details)
    return dict(verified=count, host=host, fold=fold, results=report)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    action, arg, *rest = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE / 'STARTED').exists()
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action in ('internal', 'outer'):
        print(json.dumps(audit(STAGE, arg, int(rest[0]), action == 'outer'), allow_nan=False))
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
