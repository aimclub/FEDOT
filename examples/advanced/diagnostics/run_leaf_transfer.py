"""H131-H132. H117 procedures on the eleven lower-class multiclass tasks."""
import json
from pathlib import Path
import sys

from run_adaptive_leaf_joint import Limited, CUTOFF, previous, queue, smoke


STAGE = Path(__file__).resolve().parent


def jobs(plan, host):
    assert (plan['hypothesis'], plan['secondary']) == ('H131', 'H132')
    assert plan['seed'] == 104732 and plan['folds'] == [1, 5, 8]
    assert plan['split_seed'] == 104890 and plan['assess_part'] == 2 and plan['cutoff'] == CUTOFF
    assert len(plan['tasks']) == len({t['openml_task_id'] for t in plan['tasks']}) == 11
    assert all(3 <= t['k'] <= 9 and t['host'] in queue.HOSTS for t in plan['tasks'])
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='transfer', seed=104732)
            for f in plan['folds'] for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    return [s.replace('fedot.h90.', 'fedot.h131.') for s in previous.command(root, stage, run, job)]


def policy(results):
    def score(arm):
        r = results[arm]
        alt = r['extra']
        if alt and alt['validation'] < r['initial']['validation']:
            assert r['rate'] != .1 and r['horizon'] == alt['rounds']
            return alt['validation']
        assert r['rate'] == .1 and r['horizon'] == r['initial']['rounds']
        return r['initial']['validation']

    return min(('plain', 'joint'), key=score)


def audit(stage, host):
    from adaptive_leaf_joint import audit as check
    count = queue.verify(stage)
    plan = json.loads((stage/'protocol.json').read_text())
    assert (stage/'QUEUE_FINISHED').exists()
    classes = {t['name']: t['k'] for t in plan['tasks']}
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
        r = check(run/'evidence')
        assert r['k'] == classes[job['task']] and 4 <= r['fits'] <= 6
        rows.append(dict(job=job, status='valid', chosen=policy(r['results']), **r))
    return dict(host=host, verified=count, manifest=queue.sha(stage/'manifest.json'), records=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('histogram-throughput-20261225')/'QUEUE_FINISHED').exists()
        if arg == 'copper':
            assert (STAGE.with_name('cold-capacity-20261225')/'QUEUE_FINISHED').exists()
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
