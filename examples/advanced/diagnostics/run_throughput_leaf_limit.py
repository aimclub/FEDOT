"""H122/H123. Same wall budget, disjoint TRAIN assessment."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue
from run_rate_evidence import smoke


def jobs(plan, host):
    assert plan['hypothesis'] == 'H122' and plan['host'] == host == 'ruthenium'
    assert plan['folds'] == list(range(10)) and plan['task']['openml_task_id'] == 189355
    return [dict(task='Dionis', suite='large', seed=104732, side='capacity', fold=f) for f in plan['folds']]


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h122.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f"--extra=f._order_fold={job['fold']}"]


def summarize(rows):
    if len(rows) != 10 or any(r['status'] != 'valid' for r in rows):
        return dict(complete=False)
    assert sorted(r['job']['fold'] for r in rows) == list(range(10))
    comparisons, skips = [], []
    full = short = 0.
    for r in rows:
        cells = r['cells']
        comparisons.append(cells['support_refit']['loss']/cells['control_refit']['loss'])
        pilot, refit = cells['control'], cells['control_refit']
        skips.append(pilot['loss']/refit['loss'] if pilot['stopped'] else 1.)
        full += pilot['seconds']+refit['seconds']
        short += pilot['seconds']+(0 if pilot['stopped'] else refit['seconds'])
    ratio = geometric_mean(comparisons)
    skip_ratio = geometric_mean(skips)
    return dict(complete=True, h122=ratio, h123=skip_ratio, h123_saved=1-short/full,
                support_wins=sum(v < 1 for v in comparisons),
                support_passed=ratio <= .99 and sum(v < 1 for v in comparisons) > 5,
                skip_passed=skip_ratio <= 1.002 and short <= .7*full)


def audit(host):
    from throughput_leaf_limit import audit as check
    count = queue.verify(STAGE)
    assert (STAGE/'QUEUE_FINISHED').exists()
    rows = []
    for job in jobs(json.loads((STAGE/'protocol.json').read_text()), host):
        run = STAGE/'jobs'/queue.run_name(job)
        started = json.loads((run/'STARTED').read_text())
        assert started['job'] == job and started['command'] == command(ROOT, STAGE, run, job)
        if (run/'FAILED').exists():
            rows.append(dict(job=job, status='failed'))
            continue
        process = json.loads((run/'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        assert queue.validate(run) == json.loads((run/'COMPLETE').read_text())
        rec = check(run/'evidence')
        assert rec['k'] == 355 and 290000 < rec['n'] <= 300000
        assert rec['order'][0] == ('control' if job['fold'] % 2 == 0 else 'support')
        rows.append(dict(job=job, status='valid', **rec))
    return dict(host=host, verified=count, manifest=queue.sha(STAGE/'manifest.json'), records=rows,
                summary=summarize(rows))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert not (STAGE/'STARTED').exists()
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
