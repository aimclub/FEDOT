"""H153. Matched stopping patience in two complete 100-class procedures."""
import json
from pathlib import Path
import sys
from run_histogram_throughput import Limited

import run_support_transfer as previous
from run_rate_transfer import queue, smoke


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
CUTOFF = '2026-12-25T20:37:00Z'


def jobs(plan, host):
    assert plan['hypothesis'] == 'H153' and plan['folds'] == [0, 1, 2, 5, 6, 8] and plan['seed'] == 104732
    assert plan['split_seed'] == 104890 and plan['assess_part'] == 0 and plan['secondary_split_seed'] == 104938 and plan['cutoff'] == CUTOFF
    assert [t['openml_task_id'] for t in plan['tasks']] == [168329] and host == 'dysprosium'
    assert plan['secondary_part'] == 3 and plan['job_count'] == 6
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='patience', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = [s.replace('fedot.h90.', 'fedot.h153.') for s in previous.command(root, stage, run, job)]
    return args + [f"--extra=f._order_fold={job['fold']}"]


def audit(stage, host):
    count = queue.verify(stage)
    from multiclass_patience import audit as check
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
        assert result['k'] == 100 and result['fits'] == 4
        assert abs(result['assess'] / (result['n']+result['assess']) - .05) < .001
        rows.append(dict(job=job, status='valid', **result))
    return dict(host=host, verified=count, manifest=queue.sha(stage/'manifest.json'), records=rows,
                summary=summarize(rows))


def summarize(rows):
    from statistics import geometric_mean
    if len(rows) != 6 or any(r['status'] != 'valid' for r in rows):
        return dict(passed=False)
    ratios = [r['results']['short']['fit']/r['results']['plain']['fit'] for r in rows]
    exact = sum(r['regular'] and r['prefix'] and all(r['equal'].values()) for r in rows)
    saved = sum(r['results']['plain']['initial']['budget']-r['results']['short']['initial']['budget']
                for r in rows)
    ratio = geometric_mean(ratios)
    return dict(exact=exact, saved_rounds=saved, ratio=ratio,
                passed=exact == 6 and saved >= 60 and ratio <= .95)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('pilot-temperature-20261225')/'independent.json').exists()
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
