"""H90-H92. Matched AMLB tasks with TRAIN-only assessment."""
import json
from pathlib import Path
import sys

import run_rate_transfer as original
from run_rate_transfer import BoundedQueue, queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]


def jobs(plan, host):
    assert (plan['hypothesis'], plan['secondary'], plan['additional']) == ('H90', 'H91', 'H92')
    assert plan['job_count'] == 342 and plan['minimum_support'] == 1000 and plan['split_seed'] == 104890
    historical = original.jobs(dict(plan, hypothesis='H73', secondary='H74'), host)
    return [dict(j, side='support') for j in historical]


def command(root, stage, run, job):
    return [s.replace('fedot.h73.', 'fedot.h90.') for s in original.command(root, stage, run, job)]


def reference(stage, host):
    plan = json.loads((stage / 'protocol.json').read_text())
    old = stage.with_name('rate-transfer-20261222')
    assert queue.sha(old / 'manifest.json') == plan['h73_manifests'][queue.HOSTS.index(host)]
    assert (old / 'QUEUE_FINISHED').exists() and queue.verify(old) == 1533
    previous = json.loads((old / 'protocol.json').read_text())
    assert all(previous[k] == plan[k] for k in ('tasks', 'policy', 'seed', 'thresholds', 'leaves', 'folds'))
    return plan, old


def audit(stage, host, fold):
    count = queue.verify(stage)
    from support_transfer import audit as check
    import numpy as np
    assert (stage / 'QUEUE_FINISHED').exists() and fold in original.FOLDS
    plan, old = reference(stage, host)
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
        result = check(run / 'evidence')
        base = old / 'jobs' / queue.run_name(dict(j, side='transfer'))
        assert (base / 'COMPLETE').exists()
        with np.load(run / 'evidence/partition.npz') as part:
            assert np.array_equal(part['y'], np.load(base / 'evidence/train.npy'))
        rows[j['task']] = dict(status='valid', seconds=status['duration'], **result)
    return dict(host=host, fold=fold, verified=count, results=rows)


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
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
