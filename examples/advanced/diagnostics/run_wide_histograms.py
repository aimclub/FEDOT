"""Prospective TRAIN-only width and leaf interaction panel."""
import json
from pathlib import Path
import sys

import run_histogram_throughput as prior
from run_histogram_throughput import CUTOFF, Limited, queue, smoke


STAGE = Path(__file__).resolve().parent


def jobs(plan, host):
    assert plan['hypothesis'] == 'H134' and plan['secondary'] == 'H135'
    assert plan['folds'] == [1, 2, 6, 8] and plan['seed'] == 104732
    assert plan['split_seed'] == 104890 and plan['assessment_part'] == 4 and plan['cutoff'] == CUTOFF
    assert len({t['name'] for t in plan['initial_pilot_widths']}) == 39
    wide = {t['name']: t['width'] for t in plan['initial_pilot_widths'] if t['width'] >= 256}
    assert len(wide) == len(plan['tasks']) == 8
    assert {t['name']: t['width'] for t in plan['tasks']} == wide
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='wide', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    return [s.replace('fedot.h127.', 'fedot.h134.') for s in prior.command(root, stage, run, job)]


def audit(stage, host):
    from wide_histograms import audit as check
    count = queue.verify(stage)
    plan = json.loads((stage/'protocol.json').read_text())
    assert (stage/'QUEUE_FINISHED').exists()
    planned = {t['name']: t for t in plan['tasks']}
    rows = []
    for job in jobs(plan, host):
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
        task = planned[job['task']]
        assert result['k'] == task['k'] and result['width'] >= 256
        assert result['fits'] == sum(2+int(bool(a['extra'])) for a in result['results'].values())
        rows.append(dict(job=job, status='valid', **result))
    return dict(host=host, verified=count, manifest=queue.sha(stage/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('leaf-transfer-20261225')/'QUEUE_FINISHED').exists()
        queue.jobs = lambda plan, host: Limited(jobs(plan, host))
        queue.command = command
        try:
            queue.main(STAGE.parents[2], STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
