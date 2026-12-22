"""H80 and H81 use H78's immutable fold assignments and partitions."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_nested_refit as ref
from run_rate_transfer import BoundedQueue, queue

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
BASE_COMMAND = ref.command


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H80' and plan['secondary'] == 'H81'
    assert plan['folds'] == [3] and plan['inner_folds'] == 3 and plan['seed'] == 104732
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 16
    return [dict(task=t['name'], suite=t['suite'], fold=3, side=f'leaf{f}', seed=104732, part=f)
            for f in range(3) for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    return [s.replace('fedot.h78.', 'fedot.h80.') for s in BASE_COMMAND(root, stage, run, job)]


def reference(stage, host):
    old = stage.with_name('nested-refit-20261222')
    plan = json.loads((stage / 'protocol.json').read_text())
    assert queue.sha(old / 'manifest.json') == plan['h78_manifests'][queue.HOSTS.index(host)]
    assert (old / 'QUEUE_FINISHED').exists() and queue.verify(old) == 1541
    previous = json.loads((old / 'protocol.json').read_text())
    assert all(t in previous['tasks'] for t in plan['tasks'])
    for job in jobs(plan, host):
        run = old / 'jobs' / queue.run_name(dict(job, side=f"nested{job['part']}"))
        assert (run / 'COMPLETE').exists() and not (run / 'FAILED').exists()
    return old


def audit(stage, host):
    queue.verify(stage)
    old = reference(stage, host)
    import nested_refit
    import nested_stability
    original = nested_refit.audit

    def paired(folder, fold):
        base = old / 'jobs' / folder.parent.name.replace(f'.leaf{fold}', f'.nested{fold}') / 'evidence'
        with patch.object(nested_refit, 'audit', original):
            return nested_stability.audit(folder, base, fold)

    with patch.object(ref, 'jobs', jobs), patch.object(ref, 'command', command), \
            patch.object(nested_refit, 'audit', paired):
        return ref.audit(stage, host)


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
        ref.smoke_test(Path(arg))
    else:
        raise ValueError(action)
