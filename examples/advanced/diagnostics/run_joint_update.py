"""H86/H87. Use H80 evidence and require the complete matched H78 control."""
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
    assert host in queue.HOSTS and plan['hypothesis'] == 'H86' and plan['secondary'] == 'H87'
    assert plan['folds'] == [3] and plan['inner_folds'] == 3 and plan['seed'] == 104732
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 5
    return [dict(task=t['name'], suite=t['suite'], fold=3, side=f'joint{f}', seed=104732, part=f)
            for f in range(3) for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    return [s.replace('fedot.h78.', 'fedot.h86.') for s in BASE_COMMAND(root, stage, run, job)]


def reference(stage, host):
    plan = json.loads((stage / 'protocol.json').read_text())
    dirs = {}
    for key, name, arm, count in [('h78', 'nested-refit', 'nested', 1541),
                                   ('h80', 'nested-stability', 'leaf', 1549)]:
        path = stage.with_name(name + '-20261222')
        assert queue.sha(path / 'manifest.json') == plan[key + '_manifests'][queue.HOSTS.index(host)]
        assert (path / 'QUEUE_FINISHED').exists() and queue.verify(path) == count
        previous = json.loads((path / 'protocol.json').read_text())
        assert all(t in previous['tasks'] for t in plan['tasks'])
        for j in jobs(plan, host):
            run = path / 'jobs' / queue.run_name(dict(j, side=arm + str(j['part'])))
            assert (run / 'COMPLETE').exists() and not (run / 'FAILED').exists()
        dirs[arm] = path
    return dirs


def audit(stage, host):
    queue.verify(stage)
    dirs = reference(stage, host)
    import joint_update
    import nested_refit
    original = nested_refit.audit

    def paired(folder, fold):
        def source(arm):
            return dirs[arm] / 'jobs' / folder.parent.name.replace(f'.joint{fold}', f'.{arm}{fold}') / 'evidence'

        with patch.object(nested_refit, 'audit', original):
            return joint_update.audit(folder, source('leaf'), source('nested'), fold)

    with patch.object(ref, 'jobs', jobs), patch.object(ref, 'command', command), \
            patch.object(nested_refit, 'audit', paired):
        return ref.audit(stage, host)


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
        assert (STAGE / 'QUEUE_FINISHED').exists()
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        ref.smoke_test(Path(arg))
    else:
        raise ValueError(action)
