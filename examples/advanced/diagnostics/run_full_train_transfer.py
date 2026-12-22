"""H84/H85. Reuse the H73 pilots. Outer estimates are descriptive only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_rate_transfer as original
from run_rate_transfer import BoundedQueue, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]


def jobs(plan, host):
    assert plan['hypothesis'] == 'H84' and plan['secondary'] == 'H85'
    assert plan['outer_descriptive_only'] and plan['job_count'] == 342
    historical = original.jobs(dict(plan, hypothesis='H73', secondary='H74'), host)
    return [dict(j, side='alltrain') for j in historical]


def pilot(stage, job):
    return stage.with_name('rate-transfer-20261222') / 'jobs' / queue.run_name(dict(job, side='transfer'))


def command(root, stage, run, job):
    args = [s.replace('fedot.h73.', 'fedot.h84.') for s in original.command(root, stage, run, job)]
    return args + [f'--extra=f._stopping_pilot={pilot(stage, job)/"evidence"}']


def reference(stage, host):
    plan = json.loads((stage / 'protocol.json').read_text())
    old = stage.with_name('rate-transfer-20261222')
    assert queue.sha(old / 'manifest.json') == plan['h73_manifests'][queue.HOSTS.index(host)]
    assert (old / 'QUEUE_FINISHED').exists() and queue.verify(old) == 1533
    previous = json.loads((old / 'protocol.json').read_text())
    for name in ('tasks', 'policy', 'seed', 'thresholds', 'leaves', 'folds'):
        assert previous[name] == plan[name]
    for j in jobs(plan, host):
        base = pilot(stage, j)
        assert (base / 'COMPLETE').exists() and not (base / 'FAILED').exists()
        start = json.loads((base / 'STARTED').read_text())
        ref = dict(j, side='transfer')
        assert start['job'] == ref and start['command'] == original.command(ROOT, old, base, ref)
    return plan


def audit(stage, host, fold):
    count = queue.verify(stage)
    from audit_transfer_export import verify_export
    from full_train_transfer import audit as check
    assert (stage / 'QUEUE_FINISHED').exists() and fold in original.FOLDS
    plan = reference(stage, host)
    rows = {}
    for j in jobs(plan, host):
        if j['fold'] != fold:
            continue
        run = stage / 'jobs' / queue.run_name(j)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == j and start['command'] == command(ROOT, stage, run, j)
        if (run / 'FAILED').exists():
            rows[j['task']] = dict(status='failed')
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        result = check(run / 'evidence', pilot(stage, j) / 'evidence')
        exported = verify_export(run, j, result)
        rows[j['task']] = dict(status='valid', seconds=status['duration'], amlb_export=exported, **result)
    return dict(host=host, fold=fold, verified=count, results=rows)


def smoke_test(folder):
    import frameworks.FEDOT as framework
    parent = framework.run_fedot_tabular
    ref = STAGE.with_name('rate-transfer-20261222') / 'preflight/t2/smoke'

    def run(dataset, config):
        config.framework_params['_stopping_pilot'] = str(ref)
        return parent(dataset, config)

    with patch.object(framework, 'run_fedot_tabular', run):
        smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg, *rest = sys.argv[1:]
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
        print(json.dumps(audit(STAGE, arg, int(rest[0])), allow_nan=False))
    elif action == 'smoke':
        smoke_test(Path(arg))
    else:
        raise ValueError(action)
