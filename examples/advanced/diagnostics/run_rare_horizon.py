"""H101/H102. Test the H97 rare class intervention at both paid horizons."""
import json
from pathlib import Path
import sys

import numpy as np

import run_matched_horizon as matched
from run_rate_transfer import BoundedQueue, FOLDS, queue

STAGE = Path(__file__).resolve().parent
HOST = 'ruthenium'


def jobs(plan, host):
    assert host == HOST and (plan['hypothesis'], plan['secondary']) == ('H101', 'H102')
    assert plan['folds'] == FOLDS and plan['seed'] == 104732 and plan['split_seed'] == 104890
    assert (plan['assess_part'], plan['minority_below'], plan['target']) == (0, .05, .99)
    assert (plan['learning_rate'], plan['max_delta_step'], plan['path_smooth']) == (.1, 1., 20)
    assert {t['openml_task_id'] for t in plan['tasks']} == {168868, 3945}
    assert len(plan['tasks']) == 2 and all(t['host'] == host for t in plan['tasks'])
    return [dict(task=t['name'], suite=t['suite'], fold=f, side='rare', seed=104732)
            for f in FOLDS for t in plan['tasks']]


def command(root, stage, run, job):
    return [s.replace('fedot.h93.', 'fedot.h101.') for s in matched.command(root, stage, run, job)]


def verify_split(base, other):
    with np.load(base / 'partition.npz') as data, np.load(other / 'partition.npz') as alt:
        y = data['y']
        assert np.array_equal(y, alt['y']) and np.array_equal(np.unique(y), [0, 1])
        assert not np.intersect1d(data['assess'], alt['assess']).size
        count = np.bincount(y[data['train']])
        assert min(count) * 20 < sum(count)
        return int(count.argmin())


def reference(stage, host):
    plan = json.loads((stage / 'protocol.json').read_text())
    old = stage.with_name('support-transfer-20261222')
    other = stage.with_name('policy-first-20261223')
    for path, digest, count in [(old, plan['h90_manifests'][queue.HOSTS.index(host)], 1551),
                                (other, plan['h96_manifest'], 1559)]:
        assert queue.sha(path / 'manifest.json') == digest
        assert (path / 'QUEUE_FINISHED').exists() and queue.verify(path) == count
    original = json.loads((old / 'protocol.json').read_text())
    assert all(t in original['tasks'] for t in plan['tasks'])
    refs = {}
    for j in jobs(plan, host):
        base = matched.pilot(stage, j)
        alt = other / 'jobs' / queue.run_name(dict(j, side='first'))
        for path in (base, alt):
            assert (path / 'COMPLETE').exists() and not (path / 'FAILED').exists()
        start = json.loads((base / 'STARTED').read_text())
        previous = dict(j, side='support')
        assert start['job'] == previous
        assert start['command'] == matched.ref.command(matched.ROOT, old, base, previous)
        refs[queue.run_name(j)] = verify_split(base / 'evidence', alt / 'evidence')
    return plan, refs


def diagnostics(y, p, minority, loss):
    from sklearn.metrics import average_precision_score, roc_auc_score
    mask = y == minority
    v = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    assert np.isclose(v.mean(), loss, atol=1e-12, rtol=0)
    return dict(rare_loss=float(v[mask].mean()), common_loss=float(v[~mask].mean()),
                rare_count=int(mask.sum()), auc=float(roc_auc_score(mask, p[:, minority])),
                ap=float(average_precision_score(mask, p[:, minority])))


def audit(stage, host):
    from matched_horizon import audit as check
    count = queue.verify(stage)
    assert (stage / 'QUEUE_FINISHED').exists()
    plan, refs = reference(stage, host)
    rows = []
    for j in jobs(plan, host):
        name = queue.run_name(j)
        run = stage / 'jobs' / name
        start = json.loads((run / 'STARTED').read_text())
        assert start['job'] == j and start['command'] == command(matched.ROOT, stage, run, j)
        if (run / 'FAILED').exists():
            rows.append(dict(job=j, status='failed'))
            continue
        process = json.loads((run / 'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run / 'COMPLETE').read_text())
        base = matched.pilot(stage, j) / 'evidence'
        folder = run / 'evidence'
        result = check(folder, base)
        assert result['k'] == 2
        with np.load(folder / 'partition.npz') as data:
            idx = data['assess']
            y = data['y'][idx]
        detail = {}
        for arm in ('control_refit', 'joint_refit', 'matched'):
            path = base if arm == 'control_refit' else folder
            key = 'joint_refit' if result['shared'] and arm == 'matched' else arm
            with np.load(path / f'{key}.npz') as data:
                assert np.array_equal(data['idx'], idx)
                detail[arm] = diagnostics(y, data['p'], refs[name], result['cells'][arm]['loss'])
        rows.append(dict(job=j, status='valid', seconds=status['duration'], detail=detail, **result))
    return dict(host=host, verified=count, results=rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg == HOST and not (STAGE / 'STARTED').exists()
        assert (STAGE.with_name('full-policy-transfer-20261223') / 'QUEUE_FINISHED').exists()
        reference(STAGE, arg)
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(matched.ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        matched.smoke_test(Path(arg))
    else:
        raise ValueError(action)
