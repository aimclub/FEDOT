"""H60. Single-fold capacity experiment using the frozen H43 queue safeguards."""
import csv
import json
from pathlib import Path
import sys

import run_quantile_full_benchmark as queue

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
BASE_COMMAND = queue.command


def jobs(plan, host):
    assert plan['hypothesis'] == 'H60' and plan['folds'] == [1] and plan['constraint'] == '1h8c'
    assert len(plan['tasks']) == len({t['openml_task_id'] for t in plan['tasks']}) == 39
    assert len({t['name'] for t in plan['tasks']}) == 39
    return [dict(task=t['name'], suite=t['suite'], fold=1, side='single', seed=104730)
            for i, t in enumerate(plan['tasks']) if i % 3 == queue.HOSTS.index(host)]


def command(root, stage, run, job):
    args = BASE_COMMAND(root, stage, run, job)
    args = [s.replace('fedot.h43.', 'fedot.h60.') for s in args if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}']


def verify_export(run, row, task):
    import hashlib
    import numpy as np
    import pandas as pd
    assert row['task'] == ('numerai28_6' if task == 'numerai28.6' else task)
    assert int(row['fold']) == 1 and int(row['seed']) == 104730 and row['constraint'] == '1h8c'
    assert 0 < float(row['training_duration']) <= 3240
    pred, = run.glob('results/*/predictions/**/predictions.csv')
    frame = pd.read_csv(pred, dtype={'truth': str, 'predictions': str}, keep_default_na=False)
    assert list(frame.columns[-2:]) == ['predictions', 'truth']
    classes = list(frame.columns[:-2])
    truth = pd.Index(classes).get_indexer(frame.truth)
    assert truth.min() >= 0 and np.array_equal(truth, np.load(run/'evidence/truth.npy'))
    with np.load(run/'evidence/predictions.npz') as data:
        p = data['primary']
    assert np.max(np.abs(p-frame.iloc[:, :-2].to_numpy(dtype=float))) < 1e-6
    assert np.array_equal(p.argmax(1), pd.Index(classes).get_indexer(frame.predictions))
    return hashlib.sha256(json.dumps(classes).encode()+truth.tobytes()).hexdigest()


def audit(stage, host):
    count = queue.verify(stage)
    from single_capacity import audit as check
    plan = json.loads((stage/'protocol.json').read_text())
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
        details = check(run/'evidence')
        with next((run/'results').glob('*/scores/results.csv')).open(newline='') as f:
            row, = csv.DictReader(f)
        details['label_digest'] = verify_export(run, row, job['task'])
        metric = details['metric']
        expected = 1-float(row['auc']) if metric == '1-auc' else float(row['logloss'])
        assert abs(details['scores']['primary']-expected) < 1e-5
        report[job['task']] = dict(status='valid', seconds=status['duration'], **details)
    if (stage/'QUEUE_FINISHED').exists():
        assert len(report) == 13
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
    rng = np.random.RandomState(104855)
    x = pd.DataFrame(rng.normal(size=(120, 4)), columns=list('abcd'))
    y = np.arange(120) % 3
    enc = LabelEncoder().fit(y[:90])
    dataset = SimpleNamespace(type=DatasetType.multiclass, release=lambda: None,
        target=SimpleNamespace(label_encoder=SimpleNamespace(classes=enc.classes_, transform=enc.transform)),
        train=SimpleNamespace(X=x.iloc[:90], y=pd.DataFrame({'y': y[:90]})),
        test=SimpleNamespace(X=x.iloc[90:], y=pd.DataFrame({'y': y[90:]})))
    config = Namespace(name='h60-smoke', type='classification', metric='logloss', cores=8,
                       seed=104730, max_runtime_seconds=3600, job_timeout_seconds=210,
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
    print('H60 transport OK')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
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
