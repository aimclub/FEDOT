"""H109. Use the actual H101 horizon for one plain model per case."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_rare_horizon as rare
from run_rate_transfer import BoundedQueue, queue, smoke

STAGE = Path(__file__).resolve().parent
OLD = STAGE.with_name('rare-horizon-20261223')


def jobs(plan, host):
    assert host == rare.HOST and plan['hypothesis'] == 'H109'
    assert plan['folds'] == rare.FOLDS and plan['seed'] == 104732 and plan['job_count'] == 18
    assert len(plan['tasks']) == 2 and {t['openml_task_id'] for t in plan['tasks']} == {168868, 3945}
    return [dict(task=t['name'], suite=t['suite'], fold=f, seed=104732, side='long')
            for f in plan['folds'] for t in plan['tasks']]


def source(job):
    return OLD / 'jobs' / queue.run_name(dict(job, side='rare')) / 'evidence'


def command(root, stage, run, job):
    args = rare.matched.ref.command(root, stage, run, job)
    return [s.replace('fedot.h90.', 'fedot.h109.') for s in args] + [f'--extra=f._joint={source(job)}']


def reference(host):
    from plain_horizon import horizon
    plan = json.loads((STAGE / 'protocol.json').read_text())
    assert queue.sha(OLD / 'manifest.json') == plan['h101_manifest'] and queue.verify(OLD) == 1566
    assert (OLD / 'QUEUE_FINISHED').exists()
    old, _ = rare.reference(OLD, host)
    assert old['tasks'] == plan['tasks']
    for j in jobs(plan, host):
        path = source(j)
        assert (path.parent / 'COMPLETE').exists()
        assert horizon(path) == plan['horizons'][j['task']][str(j['fold'])]
    return plan


def audit(stage, host):
    from plain_horizon import audit as check
    assert stage == STAGE and (stage / 'QUEUE_FINISHED').exists()
    count = queue.verify(stage)
    plan = reference(host)
    rows = []
    for job in jobs(plan, host):
        run = stage / 'jobs' / queue.run_name(job)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(rare.matched.ROOT, stage, run, job)
        if (run / 'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        result, y, p, counts = check(run / 'evidence', source(job))
        assert len(counts) == 2 and min(counts) * 20 < sum(counts)
        detail = rare.diagnostics(y, p, int(counts.argmin()), result['loss'])
        rows.append(dict(job=job, status='valid', seconds=status['duration'], detail=detail,
                         cells=dict(plain_long=result)))
    return dict(host=host, verified=count, results=rows)


def transport(folder):
    import frameworks.FEDOT as framework
    parent = framework.run_fedot_tabular

    def run(dataset, config):
        config.framework_params['_joint'] = str(OLD / 'preflight/rare1/smoke')
        return parent(dataset, config)

    with patch.object(framework, 'run_fedot_tabular', run):
        smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg == rare.HOST and not (STAGE / 'STARTED').exists()
        reference(arg)
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(rare.matched.ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        transport(Path(arg))
    else:
        raise ValueError(action)
