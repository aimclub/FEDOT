"""H93-H94. Require the exact H90 development split and baseline for every case."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_support_transfer as ref
from run_rate_transfer import BoundedQueue, FOLDS, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H93' and plan['secondary'] == 'H94'
    assert plan['folds'] == FOLDS and plan['seed'] == 104732 and plan['split_seed'] == 104890
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 5
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='matched', seed=104732)
            for f in FOLDS for t in plan['tasks'] if t['host'] == host]


def pilot(stage, job):
    return stage.with_name('support-transfer-20261222') / 'jobs' / queue.run_name(dict(job, side='support'))


def command(root, stage, run, job):
    args = [s.replace('fedot.h90.', 'fedot.h93.') for s in ref.command(root, stage, run, job)]
    return args + [f'--extra=f._stopping_pilot={pilot(stage, job)/"evidence"}']


def reference(stage, host):
    plan = json.loads((stage / 'protocol.json').read_text())
    source = stage.with_name('support-transfer-20261222')
    assert queue.sha(source / 'manifest.json') == plan['h90_manifests'][queue.HOSTS.index(host)]
    assert (source / 'QUEUE_FINISHED').exists() and queue.verify(source) == 1551
    old = json.loads((source / 'protocol.json').read_text())
    assert all(old[k] == plan[k] for k in ('policy', 'seed', 'thresholds', 'leaves', 'folds', 'split_seed'))
    assert all(t in old['tasks'] for t in plan['tasks'])
    for j in jobs(plan, host):
        base = pilot(stage, j)
        assert (base / 'COMPLETE').exists() and not (base / 'FAILED').exists()
        start = json.loads((base / 'STARTED').read_text())
        original = dict(j, side='support')
        assert start['job'] == original and start['command'] == ref.command(ROOT, source, base, original)
    return plan


def audit(stage, host):
    count = queue.verify(stage)
    from matched_horizon import audit as check
    assert (stage / 'QUEUE_FINISHED').exists()
    plan = reference(stage, host)
    rows = []
    for j in jobs(plan, host):
        run = stage / 'jobs' / queue.run_name(j)
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == j and start['command'] == command(ROOT, stage, run, j)
        if (run / 'FAILED').exists():
            rows.append(dict(job=j, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        result = check(run / 'evidence', pilot(stage, j) / 'evidence')
        assert result['k'] >= 10 and 'smooth_refit' in result['cells']
        rows.append(dict(job=j, status='valid', seconds=status['duration'], **result))
    return dict(host=host, verified=count, results=rows)


def smoke_test(folder):
    import frameworks.FEDOT as framework
    parent = framework.run_fedot_tabular
    refdir = STAGE.with_name('support-transfer-20261222') / 'preflight/support2/smoke'

    def run(dataset, config):
        config.framework_params['_stopping_pilot'] = str(refdir)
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
