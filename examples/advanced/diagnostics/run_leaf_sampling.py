"""H68. Single-fold capacity experiment using the frozen H43 queue safeguards."""
import csv
import json
from pathlib import Path
import sys

import run_quantile_full_benchmark as queue
from run_leaf_schedule import verify_export

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
BASE_COMMAND = queue.command


def jobs(plan, host):
    assert plan['hypothesis'] == 'H68' and plan['folds'] == [3] and plan['constraint'] == '1h8c'
    assert len(plan['tasks']) == len({t['openml_task_id'] for t in plan['tasks']}) == 38
    assert all(t['name'] != 'Dionis' for t in plan['tasks']) and plan['seed'] == 104732
    return [dict(task=t['name'], suite=t['suite'], fold=3, side='sampled', seed=104732)
            for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = BASE_COMMAND(root, stage, run, job)
    args = [s.replace('fedot.h43.', 'fedot.h68.') for s in args if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}']


def reference(stage, host):
    old = stage.with_name('leaf-schedule-20261221')
    plan = json.loads((stage/'protocol.json').read_text())
    assert queue.sha(old/'manifest.json') == plan['h63_manifests'][queue.HOSTS.index(host)]
    assert (old/'QUEUE_FINISHED').exists() and queue.verify(old) == 1516
    previous = json.loads((old/'protocol.json').read_text())
    assert plan['tasks'] == [dict(t, host=queue.HOSTS[i % 3]) for i, t in enumerate(previous['tasks'])
                            if t['name'] != 'Dionis']
    for job in jobs(plan, host):
        base = old/'jobs'/queue.run_name(dict(job, side='leaves'))
        assert (base/'COMPLETE').exists() and not (base/'FAILED').exists()
    return old


def audit(stage, host):
    count = queue.verify(stage)
    from leaf_sampling import audit as check
    plan = json.loads((stage/'protocol.json').read_text())
    old = reference(stage, host)
    report = {}
    for job in jobs(plan, host):
        run = stage/'jobs'/queue.run_name(job)
        if not (run/'STARTED').exists():
            continue
        args = json.loads((run/'STARTED').read_text())['command']
        assert args == command(ROOT, stage, run, job)
        if (run/'FAILED').exists():
            report[job['task']] = dict(status='failed')
            continue
        if not (run/'COMPLETE').exists():
            continue
        process = json.loads((run/'process.json').read_text())
        assert not process['timed_out'] and process['exit_code'] == 0 and process['seconds'] <= 3900
        status = queue.validate(run)
        assert status == json.loads((run/'COMPLETE').read_text())
        base = old/'jobs'/queue.run_name(dict(job, side='leaves'))
        assert queue.validate(base) == json.loads((base/'COMPLETE').read_text())
        details = check(run/'evidence', base/'evidence')
        with next((run/'results').glob('*/scores/results.csv')).open(newline='') as f:
            row, = csv.DictReader(f)
        details['label_digest'] = verify_export(run, row, job['task'])
        with next((base/'results').glob('*/scores/results.csv')).open(newline='') as f:
            original, = csv.DictReader(f)
        assert verify_export(base, original, job['task']) == details['label_digest']
        expected = 1-float(row['auc']) if details['metric'] == '1-auc' else float(row['logloss'])
        assert abs(details['scores']['combined']-expected) < 1e-5
        report[job['task']] = dict(status='valid', seconds=status['duration'], **details)
    if (stage/'QUEUE_FINISHED').exists():
        assert len(report) == len(jobs(plan, host))
    print(json.dumps(dict(verified=count, host=host, results=report), allow_nan=False))


def smoke(stage, path):
    """Actual AMLB transport with a synthetic frame, no task labels."""
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from amlb.data import DatasetType
    from amlb.utils import Namespace
    from frameworks.shared import caller
    import frameworks.FEDOT as framework
    path.mkdir()
    rng = np.random.RandomState(104868)
    x = pd.DataFrame(rng.normal(size=(120, 4)), columns=list('abcd'))
    y = np.arange(120) % 3
    enc = LabelEncoder().fit(y[:90])
    dataset = SimpleNamespace(type=DatasetType.multiclass, release=lambda: None,
        target=SimpleNamespace(label_encoder=SimpleNamespace(classes=enc.classes_, transform=enc.transform)),
        train=SimpleNamespace(X=x.iloc[:90], y=pd.DataFrame({'y': y[:90]})),
        test=SimpleNamespace(X=x.iloc[90:], y=pd.DataFrame({'y': y[90:]})))
    config = Namespace(name='h68-smoke', type='classification', metric='logloss', cores=8,
                       seed=104732, max_runtime_seconds=3600, job_timeout_seconds=210,
                       output_predictions_file=None, framework_params={'_capacity_dir': str(path)})

    class Retain:
        def __init__(self, **kw):
            self.path = tempfile.mkdtemp(dir=path, **kw)

        def __enter__(self):
            return self.path

        def __exit__(self, *exc):
            return False

    def config_root():
        return Namespace(root_dir=str(stage/'harness'), monitoring=Namespace(statistics=[]))

    with patch.object(caller, 'TemporaryDirectory', Retain), patch.object(caller, 'rconfig', config_root):
        framework.run_fedot_tabular(dataset, config)
    assert np.array_equal(np.load(path/'truth.npy'), y[90:])
    print('H68 transport OK')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        reference(STAGE, arg)
        queue.jobs, queue.command = jobs, command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        audit(STAGE, arg)
    elif action == 'smoke':
        smoke(STAGE, Path(arg))
    else:
        raise ValueError('run, audit or smoke')
