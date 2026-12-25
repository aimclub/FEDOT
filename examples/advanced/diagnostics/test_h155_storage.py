"""No AMLB data. Test H155 queue, unconstrained graph transport and actual lgbm dispatch."""
from datetime import timedelta
import json
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np
import pytest

import run_h155 as runner
from examples.advanced.diagnostics import evolution_h106 as hook


def plan():
    root = Path(__file__).resolve().parent
    file = root/'protocol.json'
    if not file.exists():
        file = root.parents[2]/'docs/source/benchmarks/h155-evolution-h106-plan.json'
    return json.loads(file.read_text())


def test_complete(tmp_path, monkeypatch):
    if sys.platform == 'win32':
        monkeypatch.setattr(runner.os, 'getuid', lambda: 1000, raising=False)
    seen = set()
    for host in runner.HOSTS:
        (tmp_path/'STARTED').write_text(json.dumps(dict(host=host)))
        batch = runner.jobs(plan(), host)
        assert len(batch) == 260
        for a, b in zip(batch[::2], batch[1::2]):
            assert a['side'] != b['side'] and dict(a, side=b['side']) == b
            assert a['seed'] == 105155+a['fold']
            for job in [a, b]:
                args = runner.command(Path('/root'), tmp_path, Path('/run'), job)
                assert '--extra=f._evolution_h106='+str(job['side']=='candidate').lower() in args
                assert '--extra=f._quantile_logit=false' in args and '--extra=f.with_tuning=true' in args
                assert '--extra=f.preset=best_quality' in args and '--extra=f.n_jobs=8' in args
                assert '--extra=f._portfolio=false' in args and '--extra=f._paid_allrow_tuning=false' in args
                assert f"--extra=f._tuner_random_state={job['seed']}" in args
                assert not any('num_of_generations' in x or 'pop_size' in x for x in args)
                assert '--logging=warning' in args and '--extra=f.logging_level=30' in args
                assert len([x for x in args if x.startswith('--extra=f.history_dir=')]) == 1
                seen.add(runner.run_name(job))
    assert len(seen) == 780


def test_controls():
    default = dict(use_eval_set=True, bagging_fraction=.85, early_stopping_rounds=30, boosting_type='gbdt')
    assert hook.eligible(default)
    assert hook.eligible(dict(default, fit_time_limit=27.))
    for k in hook.CONTROLLED:
        assert not hook.eligible(dict(default, **{k: .3}))
    assert not hook.eligible(dict(default, use_eval_set=False))


@pytest.mark.skipif(sys.platform == 'win32', reason='Host lock and /proc checks')
@pytest.mark.parametrize("host", ['ruthenium', 'copper'])
def test_queue(tmp_path, host):
    root = tmp_path.resolve()
    s = root/'experiments/pr1467-diagnostics-20261109/evolution-h106-v2-20261225'
    s.mkdir(parents=True)
    (s/'protocol.json').write_text(json.dumps(plan()))
    (s/'manifest.json').write_text(json.dumps({'preflight_passed': True, 'files': {}}))
    pair = runner.jobs(plan(), host)[:2]

    def command(root, stage, run, job):
        return [sys.executable, '-B', '-c', "from pathlib import Path; p=Path("+repr(str(run))+");"
                "(Path("+repr(str(runner.scratch(stage, host)/'jobs'/run.name)) + ")/'cache'/'db').write_text('test');(p/'evidence'/'operations.jsonl').write_text('example')"]

    with (patch.object(runner, 'scratch', side_effect=lambda stage, h: root/'scratch' if h=='copper' else s),
          patch.object(runner, 'jobs', return_value=pair), patch.object(runner, 'idle'),
          patch.object(runner, 'command', command), patch.object(runner, 'validate', return_value={'ok': True})):
        runner.main(root, s, host)
        for job in pair:
            d = s/'jobs'/runner.run_name(job)
            assert not (d/'cache').exists() and (d/'CACHE_REMOVED').exists()
            assert (d/'evidence/operations.jsonl').is_file() and (d/'COMPLETE').exists()
        assert json.loads((s/'QUEUE_FINISHED').read_text())['completed'] == 2
        assert not (root/'scratch').exists()
        with pytest.raises(FileExistsError):
            runner.main(root, s, host)
