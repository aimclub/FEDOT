"""No AMLB data. Test H155 queue, unconstrained graph transport and actual lgbm dispatch."""
from datetime import timedelta
import json
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np
import pytest

import run_evolution_h106 as runner
from examples.advanced.diagnostics import evolution_h106 as hook


def plan():
    root = Path(__file__).resolve().parent
    file = root/'protocol.json'
    if not file.exists():
        file = root.parents[2]/'docs/source/benchmarks/h155-evolution-h106-plan.json'
    return json.loads(file.read_text())


def test_complete():
    seen = set()
    for host in runner.HOSTS:
        batch = runner.jobs(plan(), host)
        assert len(batch) == 260
        for a, b in zip(batch[::2], batch[1::2]):
            assert a['side'] != b['side'] and dict(a, side=b['side']) == b
            assert a['seed'] == 105155+a['fold']
            for job in [a, b]:
                args = runner.command(Path('/root'), Path('/stage'), Path('/run'), job)
                assert '--extra=f._evolution_h106='+str(job['side']=='candidate').lower() in args
                assert '--extra=f._quantile_logit=false' in args and '--extra=f.with_tuning=true' in args
                assert '--extra=f.preset=best_quality' in args and '--extra=f.n_jobs=8' in args
                assert '--extra=f._portfolio=false' in args and '--extra=f._paid_allrow_tuning=false' in args
                assert f"--extra=f._tuner_random_state={job['seed']}" in args
                assert not any('num_of_generations' in x or 'pop_size' in x for x in args)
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
def test_queue(tmp_path):
    root = tmp_path.resolve()
    s = root/'experiments/pr1467-diagnostics-20261109/evolution-h106-v2-20261225'
    s.mkdir(parents=True)
    (s/'protocol.json').write_text(json.dumps(plan()))
    (s/'manifest.json').write_text(json.dumps({'preflight_passed': True, 'files': {}}))
    pair = runner.jobs(plan(), 'dysprosium')[:2]

    def command(root, stage, run, job):
        return [sys.executable, '-B', '-c', "from pathlib import Path; p=Path("+repr(str(run))+");"
                "(p/'cache'/'db').write_text('test');(p/'evidence'/'operations.jsonl').write_text('example')"]

    with (patch.object(runner, 'jobs', return_value=pair), patch.object(runner, 'idle'),
          patch.object(runner, 'command', command), patch.object(runner, 'validate', return_value={'ok': True})):
        runner.main(root, s, 'dysprosium')
        for job in pair:
            d = s/'jobs'/runner.run_name(job)
            assert not (d/'cache').exists() and (d/'CACHE_REMOVED').exists()
            assert (d/'evidence/operations.jsonl').is_file() and (d/'COMPLETE').exists()
        assert json.loads((s/'QUEUE_FINISHED').read_text())['completed'] == 2
        with pytest.raises(FileExistsError):
            runner.main(root, s, 'dysprosium')


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the frozen FEDOT runtime')
@pytest.mark.parametrize('k', [2, 3])
def test_pipeline(k, tmp_path):
    import pandas as pd
    from fedot.api.experimental.adaptive_lightgbm import fit_adaptive_lightgbm
    from fedot.core.data.data import InputData
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed

    x = pd.DataFrame(np.random.RandomState(105156+k).normal(size=(210, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(210) % 4)
    d = InputData.from_dataframe(x, pd.Series(np.arange(len(x)) % k, name='y'), categorical_idx=[6])
    ref = fit_adaptive_lightgbm(d, seed=105155, n_jobs=8)
    expected = ref.pipeline.predict(d, output_mode='full_probs').predict
    for enabled in (False, True):
        s = tmp_path/str(enabled)
        s.mkdir()
        hook.install(s, enabled)
        try:
            set_random_seed(105155)
            pipe = Pipeline(PipelineNode('lgbm'))
            pipe.fit(d, n_jobs=8, time_constraint=timedelta(seconds=30))
            out = pipe.predict(d, output_mode='full_probs').predict
            impl = pipe.root_node.fitted_operation
            assert hasattr(impl, 'h106_selected_') == enabled
            if enabled:
                assert impl.h106_selected_ == (ref.leaves, ref.selected.rate, ref.refit_rounds)
                np.testing.assert_allclose(out, expected, rtol=0, atol=1e-10)
            recovered = pickle.loads(pickle.dumps(pipe))
            assert np.array_equal(recovered.predict(d, output_mode='full_probs').predict, out)
            tuned = Pipeline(PipelineNode('lgbm'))
            tuned.root_node.parameters = dict(num_leaves=7, learning_rate=.042)
            tuned.fit(d, n_jobs=8, time_constraint=timedelta(seconds=30))
            assert not hasattr(tuned.root_node.fitted_operation, 'h106_selected_')
            assert tuned.root_node.fitted_operation.model.num_leaves == 7
            records = [json.loads(x) for x in (s/'operations.jsonl').read_text().splitlines()]
            assert [r['active'] for r in records[1:]] == [enabled, False]
            if enabled:
                active = records[1]
                assert active['budget'] == 27 and 0 < active['caps'][0] <= 9
                assert len(active['caps']) == 1+len(active['pilots'])
        finally:
            hook.uninstall_for_test()
