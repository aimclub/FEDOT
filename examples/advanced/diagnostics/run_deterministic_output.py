"""Cold-process comparison of native stability before and after terminal prediction."""
import json
from pathlib import Path
import sys

from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue
from run_rate_evidence import smoke


def jobs(plan, host):
    assert plan['hypothesis'] == 'H144' and plan['secondary'] == 'H145' and plan['additional'] == 'H146'
    assert host == plan['host'] == 'copper' and plan['secondary_part'] == 3
    assert plan['task']['openml_task_id'] == 189355 and plan['folds'] == list(range(10))
    arms = plan['arms']
    assert arms == ['auto', 'auto_omit', 'fixed', 'omit', 'support', 'fast']
    out = []
    for f in plan['folds']:
        offset = f % 6
        order = arms[offset:]+arms[:offset]
        for arm in (order if f % 2 == 0 else order[::-1]):
            out.append(dict(task='Dionis', suite='large', seed=104732, side=arm, fold=f))
    return out


def summarize(rows):
    from run_root_output import summarize as prior
    if len(rows) != 60 or any(r['status'] != 'valid' for r in rows):
        return dict(complete=False)
    panel = {(r['job']['fold'], r['job']['side']): r for r in rows}
    assert len(panel) == 60
    result = prior([r for r in rows if not r['job']['side'].startswith('auto')])
    stable = sum(r['stable'] for r in rows)
    auto_equal = deterministic_equal = 0
    exact_auto_predictions = 0
    for f in range(10):
        a, b, x, y = [panel[f, arm] for arm in ['auto', 'auto_omit', 'fixed', 'omit']]
        for key in ['n', 'k', 'split', 'assessment_sha']:
            assert a[key] == b[key] == x[key] == y[key]
        for r in (a, b):
            assert r['rounds'] == 20 and not r['stopped'] and .25 <= r['fraction'] <= .35
        auto_equal += int(a['before'] == b['before'])
        deterministic_equal += int(x['before'] == y['before'])
        exact_auto_predictions += int(a['hashes']['probabilities'] == b['hashes']['probabilities'])
    valid = stable == 60
    fixed = result.pop('h139')
    dynamic = result.pop('h140')
    return dict(result, stable=stable, auto_equal=auto_equal, deterministic_equal=deterministic_equal,
                auto_predictions=exact_auto_predictions, h144=valid and auto_equal < 10,
                h145=valid and deterministic_equal == 10 and fixed,
                h146=valid and deterministic_equal == 10 and dynamic)


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h144.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f"--extra=f._det_arm={job['side']}"]


def audit(host):
    from deterministic_output import audit as check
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
    return dict(host=host, verified=count, manifest=queue.sha(STAGE/'manifest.json'), records=rows, summary=summarize(rows))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert not (STAGE/'STARTED').exists()
        assert (STAGE.with_name('sampled-regularization-20261225')/'QUEUE_FINISHED').exists()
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
