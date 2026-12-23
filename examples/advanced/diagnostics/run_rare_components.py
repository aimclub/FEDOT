"""Only fill the two missing cells at the H101 horizon."""
import json
from pathlib import Path
import sys

import run_plain_horizon as plain
from run_rate_transfer import BoundedQueue, queue

STAGE = Path(__file__).resolve().parent
OLD = STAGE.with_name('plain-joint-horizon-20261223')


def jobs(plan, host):
    assert (plan['hypothesis'], plan['secondary']) == ('H110', 'H111')
    assert plan['components'] == {'bound': {'max_delta_step': 1.}, 'smooth': {'path_smooth': 20.}}
    assert host == 'ruthenium' and plan['folds'] == plain.rare.FOLDS and plan['seed'] == 104732
    assert len(plan['tasks']) == 2 and {t['openml_task_id'] for t in plan['tasks']} == {168868, 3945}
    return [dict(task=t['name'], suite=t['suite'], fold=f, seed=104732, side='components')
            for f in plan['folds'] for t in plan['tasks']]


def control(job):
    return OLD / 'jobs' / queue.run_name(dict(job, side='long')) / 'evidence'


def command(root, stage, run, job):
    return [s.replace('fedot.h109.', 'fedot.h110.') for s in plain.command(root, stage, run, job)]


def reference(host):
    from plain_horizon import horizon
    plan = json.loads((STAGE / 'protocol.json').read_text())
    assert queue.sha(OLD / 'manifest.json') == plan['h109_manifest'] and queue.verify(OLD) == 1574
    assert (OLD / 'QUEUE_FINISHED').exists()
    old = json.loads((OLD / 'protocol.json').read_text())
    assert all(old[k] == plan[k] for k in ('tasks', 'horizons', 'h101_manifest'))
    assert queue.sha(plain.OLD / 'manifest.json') == plan['h101_manifest'] and queue.verify(plain.OLD) == 1566
    for j in jobs(plan, host):
        path = control(j)
        assert (path.parent / 'COMPLETE').exists() and (plain.source(j).parent / 'COMPLETE').exists()
        rounds = horizon(plain.source(j))
        rec = json.loads((path / 'plain_long.json').read_text())
        assert rounds == plan['horizons'][j['task']][str(j['fold'])] == rec['rounds']
    return plan


def audit(stage, host):
    from rare_components import audit as check
    assert stage == STAGE and (stage / 'QUEUE_FINISHED').exists()
    count = queue.verify(stage)
    plan = reference(host)
    rows = []
    for job in jobs(plan, host):
        run = stage / 'jobs' / queue.run_name(job)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(plain.rare.matched.ROOT, stage, run, job)
        if (run / 'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        result = check(run / 'evidence', plain.source(job), control(job))
        counts = result['counts']
        assert len(counts) == 2 and min(counts) * 20 < sum(counts)
        rows.append(dict(job=job, status='valid', seconds=status['duration'], **result))
    return dict(host=host, verified=count, results=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg == 'ruthenium' and not (STAGE / 'STARTED').exists()
        reference(arg)
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(plain.rare.matched.ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        plain.transport(Path(arg))
    else:
        raise ValueError(action)
