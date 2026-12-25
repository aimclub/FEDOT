"""H127 and H128. Rotate three procedures on the resource-intensive panel."""
import json
from pathlib import Path
import sys
import time

import run_support_transfer as previous
from run_rate_transfer import queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
CUTOFF = '2026-12-25T20:37:00Z'


def jobs(plan, host):
    assert plan['hypothesis'] == 'H127' and plan['folds'] == [0, 4, 9] and plan['seed'] == 104732
    assert plan['split_seed'] == 104890 and plan['assessment_part'] == 3 and plan['cutoff'] == CUTOFF
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 6
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='histogram', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


class Limited(list):
    def __iter__(self):
        for j in super().__iter__():
            if time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) >= CUTOFF:
                raise TimeoutError('No additional starts')
            yield j


def command(root, stage, run, job):
    args = [s.replace('fedot.h90.', 'fedot.h127.') for s in previous.command(root, stage, run, job)]
    return args + [f"--extra=f._order_fold={job['fold']}"]


def audit(stage, host):
    count = queue.verify(stage)
    from histogram_throughput import audit as check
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
        result = check(run/'evidence', job['fold'])
        assert 2 <= result['k'] < 100 and 6 <= result['fits'] <= 9
        rows.append(dict(job=job, status='valid', **result))
    return dict(host=host, verified=count, manifest=queue.sha(stage/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('adaptive-leaf-joint-20261225')/'QUEUE_FINISHED').exists()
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
