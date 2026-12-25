"""Cold-process comparison of unused terminal TRAIN outputs."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue
from run_rate_evidence import smoke


def jobs(plan, host):
    assert plan['hypothesis'] == 'H139' and plan['secondary'] == 'H140'
    assert host == plan['host'] == 'ruthenium' and plan['secondary_part'] == 2
    assert plan['task']['openml_task_id'] == 189355 and plan['folds'] == list(range(10))
    arms = plan['arms']
    assert arms == ['fixed', 'omit', 'support', 'fast']
    out = []
    for f in plan['folds']:
        offset = f % 4
        for arm in arms[offset:]+arms[:offset]:
            out.append(dict(task='Dionis', suite='large', seed=104732, side=arm, fold=f))
    return out


def summarize(rows):
    if len(rows) != 40 or any(r['status'] != 'valid' for r in rows):
        return dict(complete=False)
    panel = {(r['job']['fold'], r['job']['side']): r for r in rows}
    assert len(panel) == 40
    fixed, dynamic = [], []
    for f in range(10):
        a, b, c, d = [panel[f, arm] for arm in ['fixed', 'omit', 'support', 'fast']]
        for key in ['n', 'k', 'split', 'assessment_sha']:
            assert a[key] == b[key] == c[key] == d[key]
        for x in [a, b, d]:
            assert .25 <= x['fraction'] <= .35
        assert .80 <= c['fraction'] <= .90
        fixed.append((a, b))
        dynamic.append((c, d))
    exact = all(a['rounds'] == b['rounds'] == 20 and a['hashes'] == b['hashes']
                and a['loss'] == b['loss'] and not (a['stopped'] or b['stopped']) for a, b in fixed)
    elapsed = geometric_mean(b['fit']/a['fit'] for a, b in fixed)
    share = sum(a['prediction_seconds'] for a, _ in fixed) / sum(a['fit'] for a, _ in fixed)
    clock = all(c['stopped'] and d['stopped'] for c, d in dynamic)
    wins = sum(d['loss'] < c['loss'] for c, d in dynamic)
    ratios = {key: geometric_mean(d[key]/c[key] for c, d in dynamic) for key in ['loss', 'fit', 'rounds']}
    passed = exact and elapsed <= .85
    return dict(complete=True, exact=exact, fixed_ratio=elapsed, fixed_share=share, h139=passed,
                h140=passed and clock and wins > 5 and ratios['loss'] <= .99 and ratios['fit'] <= 1.,
                wins=wins, clock=clock, dynamic=ratios)


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h139.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f"--extra=f._root_arm={job['side']}"]


def audit(host):
    from root_output import audit as check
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
        assert (STAGE.with_name('near-full-leaves-20261225')/'QUEUE_FINISHED').exists()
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
