"""H82/H83. Two predeclared one-pass budget policies using matched H78 controls."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_nested_refit as ref
from run_rate_transfer import BoundedQueue, queue, smoke

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
BASE_COMMAND = ref.command


def jobs(plan, host):
    assert host in queue.HOSTS and plan['hypothesis'] == 'H82' and plan['secondary'] == 'H83'
    assert plan['folds'] == [3] and plan['inner_folds'] == 3 and plan['seed'] == 104732
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 38
    return [dict(task=t['name'], suite=t['suite'], fold=3, side=f'once{f}', seed=104732, part=f,
                 horizons=plan['horizons'][t['name']][str(f)])
            for f in range(3) for t in plan['tasks'] if t['host'] == host]


def command(root, stage, run, job):
    args = [s.replace('fedot.h78.', 'fedot.h82.') for s in BASE_COMMAND(root, stage, run, job)]
    return args + [f"--extra=f._reference_rounds={job['horizons']['paid']}",
                   f"--extra=f._transfer_rounds={job['horizons']['transfer']}"]


def reference(stage, host):
    old = stage.with_name('nested-refit-20261222')
    plan = json.loads((stage / 'protocol.json').read_text())
    assert queue.sha(old / 'manifest.json') == plan['h78_manifests'][queue.HOSTS.index(host)]
    assert (old / 'QUEUE_FINISHED').exists() and queue.verify(old) == 1541
    assert plan['tasks'] == json.loads((old / 'protocol.json').read_text())['tasks']
    for job in jobs(plan, host):
        run = old / 'jobs' / queue.run_name(dict(job, side=f"nested{job['part']}"))
        assert (run / 'COMPLETE').exists() and not (run / 'FAILED').exists()
        assert json.loads((run / 'evidence/control.json').read_text())['rounds'] == job['horizons']['paid']
    return old


def audit(stage, host):
    queue.verify(stage)
    old = reference(stage, host)
    import nested_refit
    import one_pass
    original = nested_refit.audit
    plan = json.loads((stage / 'protocol.json').read_text())
    by_name = {queue.run_name(j): j for j in jobs(plan, host)}

    def paired(folder, fold):
        job = by_name[folder.parent.name]
        base = old / 'jobs' / queue.run_name(dict(job, side=f'nested{fold}')) / 'evidence'
        with patch.object(nested_refit, 'audit', original):
            return one_pass.audit(folder, base, fold, job['horizons'])

    with patch.object(ref, 'jobs', jobs), patch.object(ref, 'command', command), \
            patch.object(nested_refit, 'audit', paired):
        return ref.audit(stage, host)


def smoke_test(folder):
    import frameworks.FEDOT as framework
    original = framework.run_fedot_tabular

    def run(dataset, config):
        config.framework_params.update(_assessment_fold=2, _reference_rounds=1, _transfer_rounds=80)
        return original(dataset, config)

    with patch.object(framework, 'run_fedot_tabular', run):
        smoke(STAGE, folder)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE / 'STARTED').exists()
        reference(STAGE, arg)
        queue.jobs = lambda plan, host: BoundedQueue(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE / 'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'audit':
        assert (STAGE / 'QUEUE_FINISHED').exists()
        print(json.dumps(audit(STAGE, arg), allow_nan=False))
    elif action == 'smoke':
        smoke_test(Path(arg))
    else:
        raise ValueError(action)
