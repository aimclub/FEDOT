"""H78–H79. Three disjoint assessment parts within each fold 3 TRAIN."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from run_rate_transfer import BASE_COMMAND, BoundedQueue, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H78' and plan['secondary'] == 'H79'
    assert plan['folds'] == [3] and plan['inner_folds'] == 3 and plan['seed'] == 104732
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 38
    return [dict(task=t['name'], suite=t['suite'], fold=3, side=f'nested{f}', seed=104732, part=f)
            for f in range(3) for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = BASE_COMMAND(root, stage, run, job)
    args = [s.replace('fedot.h43.', 'fedot.h78.') for s in args if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}', f"--extra=f._assessment_fold={job['part']}"]


def audit(stage, host):
    count = queue.verify(stage)
    from nested_refit import audit as check
    import numpy as np
    plan = json.loads((stage / 'protocol.json').read_text())
    rows, seen, labels = [], {}, {}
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
        details = check(run / 'evidence', job['part'])
        key = job['task']
        with np.load(run / 'evidence/partition.npz') as data:
            assert np.array_equal(labels.setdefault(key, data['y']), data['y'])
            seen.setdefault(key, np.zeros(len(data['y']), dtype=int))[data['assess']] += 1
        rows.append(dict(job=job, status='valid', seconds=status['duration'], **details))
    complete = sorted(name for name, visits in seen.items() if np.all(visits == 1))
    return dict(verified=count, host=host, complete=complete, results=rows)


def smoke_test(folder):
    import frameworks.FEDOT as framework
    original = framework.run_fedot_tabular

    def run(dataset, config):
        config.framework_params['_assessment_fold'] = 2
        return original(dataset, config)

    with patch.object(framework, 'run_fedot_tabular', run):
        smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE / 'STARTED').exists()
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
        smoke_test(Path(arg))
    else:
        raise ValueError(action)
