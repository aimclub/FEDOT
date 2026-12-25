"""Cold-process comparison of native LightGBM sampling strategies."""
import json
from pathlib import Path
import sys

from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue
from run_rate_evidence import smoke


def jobs(plan, host):
    assert plan['hypothesis'] == 'H136' and plan['secondary'] == 'H137'
    assert plan['hosts'] == dict(ruthenium=[0, 2, 4, 6, 8], dysprosium=[1, 3, 5, 7, 9])
    assert plan['task']['openml_task_id'] == 189355 and plan['secondary_part'] == 1
    arms = plan['arms']
    assert arms == ['support', 'goss', 'uniform']
    out = []
    for f in plan['hosts'][host]:
        offset = f % 3
        for arm in arms[offset:]+arms[:offset]:
            out.append(dict(task='Dionis', suite='large', seed=104732, side=arm, fold=f))
    return out


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h136.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f"--extra=f._sampling_arm={job['side']}"]


def audit(host):
    from gradient_sampling import audit as check
    count = queue.verify(STAGE)
    assert (STAGE/'QUEUE_FINISHED').exists()
    rows = []
    for job in jobs(json.loads((STAGE/'protocol.json').read_text()), host):
        run = STAGE/'jobs'/queue.run_name(job)
        started = json.loads((run/'STARTED').read_text())
        assert started['job'] == job and started['command'] == command(ROOT, STAGE, run, job)
        assert started['utc'] < '2026-12-25T20:37:00Z'
        if (run/'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run/'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        assert queue.validate(run) == json.loads((run/'COMPLETE').read_text())
        rec = check(run/'evidence', job['side'])
        assert rec['k'] == 355 and 350000 < rec['n'] < 360000
        rows.append(dict(job=job, status='valid', **rec))
    return dict(host=host, verified=count, manifest=queue.sha(STAGE/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('wide-histograms-20261225')/'QUEUE_FINISHED').exists()
        queue.jobs = lambda plan, host: Limited(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(arg), allow_nan=False))
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError(action)
