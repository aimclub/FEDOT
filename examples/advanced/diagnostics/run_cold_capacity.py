"""H129/H130. Separate AMLB processes for all procedures."""
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from run_integrated_h106 import ROOT, STAGE, Limited, command as previous, queue
from run_rate_evidence import smoke


def jobs(plan, host):
    assert plan['hypothesis'] == 'H129' and plan['host'] == host == 'copper'
    assert plan['folds'] == list(range(10)) and plan['task']['openml_task_id'] == 189355
    arms = plan['arms']
    assert arms == ['native', 'integrated', 'support', 'direct']
    out = []
    for fold in plan['folds']:
        offset = fold % len(arms)
        for side in arms[offset:]+arms[:offset]:
            out.append(dict(task='Dionis', suite='large', seed=104732, side=side, fold=fold))
    return out


def command(root, stage, run, job):
    args = [s.replace('fedot.h116.', 'fedot.h129.') for s in previous(root, stage, run, job)
            if not s.startswith('--extra=f._h106=')]
    return args + [f"--extra=f._capacity_arm={job['side']}"]


def summarize(rows):
    if len(rows) != 40 or any(r['status'] != 'valid' for r in rows):
        return dict(complete=False)
    panel = {(r['job']['fold'], r['job']['side']): r for r in rows}
    assert len(panel) == 40
    folds = range(10)
    for f in folds:
        native, original, support, direct = [panel[f, arm] for arm in ['native', 'integrated', 'support', 'direct']]
        assert native['splits']['pilot'] == support['splits']['pilot'] == original['splits']['pilot']
        assert original['splits']['full'] == direct['splits']['full']
        assert len({r['split_sha'] for r in (native, original, support, direct)}) == 1
    summary = dict(complete=True)
    for arm in ['integrated', 'support', 'direct']:
        def ratio(control, metric):
            return geometric_mean(panel[f, arm][metric]/panel[f, control][metric] for f in folds)
        native = ratio('native', 'loss')
        baseline = ratio('integrated', 'loss')
        elapsed = ratio('integrated', 'fit')
        wins = sum(panel[f, arm]['loss'] < panel[f, 'integrated']['loss'] for f in folds)
        summary[arm] = dict(vs_native=native, vs_integrated=baseline, fit_ratio=elapsed, wins=wins)
        if arm != 'integrated':
            summary[arm]['passed'] = baseline <= .99 and wins > 5 and native <= 1.002 and elapsed <= .7
    summary['clocked'] = sum(panel[f, 'support']['records']['support']['stopped'] for f in folds)
    summary['support']['passed'] &= summary['clocked'] == 10
    return summary


def audit(host):
    from cold_capacity import audit as check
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
        rec = check(run/'evidence', job['side'])
        assert rec['k'] == 355 and 350000 < rec['n'] < 360000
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
