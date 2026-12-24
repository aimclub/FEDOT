"""Paired H116 AMLB queue. No mutation of previously started stages."""
import json
from pathlib import Path
import sys
import time

from run_rate_evidence import BASE_COMMAND, queue

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
CUTOFF = '2026-12-25T20:37:00Z'


def jobs(plan, host):
    assert plan['hypothesis'] == 'H116' and plan['constraint'] == '1h8c'
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 39
    assert plan['last_start_exclusive'] == CUTOFF and plan['seed_base'] == 104916
    batch = []
    for fold in plan['folds']:
        for i, t in enumerate(plan['tasks']):
            if queue.HOSTS[i % 3] == host:
                sides = ['baseline', 'candidate']
                if (fold+i) % 2:
                    sides.reverse()
                for side in sides:
                    batch.append(dict(task=t['name'], suite=t['suite'], fold=fold,
                                      side=side, seed=104916+fold))
    assert len({queue.run_name(j) for j in batch}) == len(batch) == 260
    return batch


class Limited(list):
    def __iter__(self):
        for j in super().__iter__():
            if time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) >= CUTOFF:
                raise TimeoutError('No new starts before deadline')
            yield j


def command(root, stage, run, job):
    args = [s.replace('fedot.h43.', 'fedot.h116.') for s in BASE_COMMAND(root, stage, run, job)
            if not s.startswith('--extra=f.')]
    return args + [f'--extra=f._capacity_dir={run/"evidence"}',
                   '--extra=f._h106=' + str(job['side'] == 'candidate').lower()]


def smoke(folder):
    from unittest.mock import patch
    import frameworks.FEDOT as framework
    import run_rate_evidence
    original = framework.run_fedot_tabular
    folder.mkdir()
    for side in ('baseline', 'candidate'):
        def invoke(data, config):
            config.name, config.seed = 'h116-smoke', 104916
            config.framework_params['_h106'] = side == 'candidate'
            return original(data, config)
        with patch.object(framework, 'run_fedot_tabular', invoke):
            run_rate_evidence.smoke(STAGE, folder/side)
        evidence = json.loads((folder/side/'training.json').read_text())
        assert evidence['candidate'] == (side == 'candidate')
        print('H116', side, evidence)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    action, arg = sys.argv[1:]
    if action == 'run':
        assert arg in queue.HOSTS and not (STAGE/'STARTED').exists()
        queue.jobs = lambda plan, host: Limited(jobs(plan, host))
        queue.command = command
        try:
            queue.main(ROOT, STAGE, arg)
        except BaseException as exc:
            queue.save(STAGE/'QUEUE_FAILED', dict(error=repr(exc)))
            raise
    elif action == 'smoke':
        smoke(Path(arg))
    else:
        raise ValueError(action)
