"""H147. Archived plan for refreshing H138 leaves. Execution disabled."""
import json
from pathlib import Path
import sys
from run_histogram_throughput import Limited

import run_support_transfer as previous
from run_rate_transfer import queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
CUTOFF = '2026-12-25T20:37:00Z'


def verify_old(stage, host):
    plan = json.loads((stage/'protocol.json').read_text())
    old = stage.with_name('near-full-leaves-20261225')
    assert (old/'QUEUE_FINISHED').exists() and queue.sha(old/'manifest.json') == plan['source'][host]
    assert queue.verify(old) == 1570
    for job in jobs(plan, host):
        run = old/'jobs'/queue.run_name(dict(job, side='nearfull'))
        assert (run/'COMPLETE').exists() and not (run/'FAILED').exists()
        assert not (run/'evidence'/'joint_extra.json').exists()
        assert json.loads((run/'evidence'/'joint-choice.json').read_text())[0] == .1


def jobs(plan, host):
    assert plan['hypothesis'] == 'H147' and plan['folds'] == [0, 4, 9] and plan['seed'] == 104732
    assert plan['split_seed'] == 104890 and plan['assess_part'] == 0 and plan['secondary_split_seed'] == 104938 and plan['cutoff'] == CUTOFF
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 5
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='refresh', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = [s.replace('fedot.h90.', 'fedot.h147.') for s in previous.command(root, stage, run, job)]
    return args + [f"--extra=f._order_fold={job['fold']}"]


def audit(stage, host):
    count = queue.verify(stage)
    from refresh_leaves import audit as check, source
    verify_old(stage, host)
    assert (stage/'QUEUE_FINISHED').exists()
    rows = []
    for job in jobs(json.loads((stage/'protocol.json').read_text()), host):
        run = stage/'jobs'/queue.run_name(job)
        start = json.loads((run/'STARTED').read_text())
        assert start['job'] == job and start['command'] == command(stage.parents[2], stage, run, job)
        assert start['utc'] < CUTOFF
        if (run/'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run/'process.json').read_text())
        assert process['exit_code'] == 0 and not process['timed_out'] and process['seconds'] <= 3900
        assert queue.validate(run) == json.loads((run/'COMPLETE').read_text())
        result = check(run/'evidence', source(run/'evidence'))
        assert 10 <= result['k'] <= 100
        assert result['pilot_fit'] + max(queue.validate(run)['duration'], process['seconds']) <= 3600
        rows.append(dict(job=job, status='valid', **result))
    return dict(host=host, verified=count, manifest=queue.sha(stage/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action != 'audit':
        raise RuntimeError('H147 closed at preflight')
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('sampled-regularization-20261225')/'QUEUE_FINISHED').exists()
        verify_old(STAGE, arg)
        queue.jobs = lambda plan, host: Limited(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
