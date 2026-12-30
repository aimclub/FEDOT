from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import MagicMock, Mock

from fedot.api.api_utils.assumptions.tuning_budget import bounded_composition_resources, bounded_tuning_resources


def test_expensive_composition_reserves_tuning_and_bounds_cv_overrun():
    from fedot.api.time import ApiTime

    composing, evaluation = bounded_composition_resources(3240, 1944, 388.4)
    assert composing == 1296
    assert round(evaluation, 1) == 776.8
    assert bounded_composition_resources(3240, 1944, 10) is None
    assert bounded_composition_resources(3240, 1944, 600) is None

    timer = ApiTime(time_for_automl=54, with_tuning=True)
    timer.assumption_fit_spend_time_single_fold = timedelta(seconds=77.7)
    timer.assumption_fit_spend_time = timedelta(seconds=388.4)
    timer.composing_spend_time = timedelta(seconds=composing + evaluation)
    assert timer.have_time_for_tuning()
    timer.composing_spend_time = timedelta(minutes=40)
    assert not timer.have_time_for_tuning()


def test_large_workload_reserves_two_bounded_cv_evaluations():
    search, evaluation, folds = bounded_tuning_resources(960, 43, 5)
    assert (search, evaluation, folds) == (480, 240, 3)
    assert search + 2 * evaluation == 960
    assert bounded_tuning_resources(2640, 81.5, 5) == (1320, 660, 3)


def test_small_or_unbounded_tuning_preserves_original_cv():
    assert bounded_tuning_resources(960, 2, 5) is None
    assert bounded_tuning_resources(0, 43, 5) is None
    assert bounded_tuning_resources(960, 43, None) is None


def test_fast_initial_fit_does_not_allow_heavy_tuning_candidates_to_overrun():
    # The initial assumption may fit quickly even when evolution chooses a
    # costly model. Limit entire tuning trials rather than assuming its fit time.
    search, evaluation, folds = bounded_tuning_resources(1860, 22.2, 5)
    assert (search, evaluation, folds) == (930, 465, 3)
    assert search + 2 * evaluation == 1860
    assert bounded_tuning_resources(2040, 12.2, 5) == (1020, 510, 3)


def test_complex_evolved_pipeline_gets_a_cv_deadline_even_with_fast_baseline():
    assert bounded_tuning_resources(1560, 8.6, 5) is None
    assert bounded_tuning_resources(1560, 8.6, 5, complex_pipeline=True) == (780, 390, 3)
    assert bounded_tuning_resources(960, 2, 5, complex_pipeline=True) == (480, 240, 3)


def _chained_tuner_builder():
    builder = Mock()
    for method in ('with_tuner', 'with_metric', 'with_iterations', 'with_timeout', 'with_eval_time_constraint',
                   'with_evaluation_time_constraint', 'with_cv_folds', 'with_random_seed', 'with_evaluation_mode',
                   'with_n_jobs', 'with_history', 'with_requirements'):
        getattr(builder, method).return_value = builder
    return builder


def _composer_for_tuning(monkeypatch, composing_minutes, single_fold_seconds, cv_seconds):
    from fedot.api.api_utils import api_composer
    from fedot.api.time import ApiTime

    params = Mock()
    params.get.side_effect = lambda key, default=None: {'cv_folds': 5}.get(key, default)
    params.composer_requirements.max_graph_fit_time = timedelta(seconds=324)
    composer = api_composer.ApiComposer(params, ['roc_auc'])
    composer.timer = ApiTime(time_for_automl=54, with_tuning=True)
    composer.timer.composing_spend_time = timedelta(minutes=composing_minutes)
    composer.timer.assumption_fit_spend_time_single_fold = timedelta(seconds=single_fold_seconds)
    composer.timer.assumption_fit_spend_time = timedelta(seconds=cv_seconds)
    builder = _chained_tuner_builder()
    monkeypatch.setattr(api_composer, 'TunerBuilder', Mock(return_value=builder))
    return composer, builder


def test_gp_composer_passes_cv_evaluation_deadline():
    from fedot.core.composer.gp_composer.gp_composer import GPComposer
    from fedot.core.optimisers.evaluation_hooks import EvolutionHooks
    from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode

    requests = []
    requirements = Mock(cv_folds=5, parallelization_mode='sequential', n_jobs=8,
                        max_graph_fit_time=timedelta(seconds=324),
                        evaluation_time_constraint=timedelta(seconds=778),
                        evaluation_mode=PipelineEvaluationMode.default,
                        collect_intermediate_metric=False)
    composer = GPComposer(Mock(), requirements,
                          evolution_hooks=EvolutionHooks(evaluator_factory=lambda r: requests.append(r) or Mock()))
    composer._convert_opt_results_to_pipeline = Mock(return_value=(Mock(), []))

    composer.compose_pipeline_with_tensor_data(Mock())

    assert requests[0].evaluation_time_constraint == timedelta(seconds=778)


def test_composer_bounds_tuning_of_complex_pipeline_after_fast_initial_fit(monkeypatch):
    from fedot.core.pipelines.pipeline import Pipeline

    composer, builder = _composer_for_tuning(monkeypatch, composing_minutes=27, single_fold_seconds=8.6,
                                             cv_seconds=43)
    pipeline = Mock(spec=Pipeline)
    pipeline.nodes = [Mock() for _ in range(6)]

    history = Mock()
    composer.tune_final_pipeline(Mock(), pipeline, history=history)

    builder.with_history.assert_called_once_with(history)
    builder.with_cv_folds.assert_called_once_with(3)
    assert builder.with_evaluation_time_constraint.call_args.args[0] is not None
    builder.build.return_value.tune.assert_called_once_with(pipeline)


def test_api_composer_keeps_tuning_enabled_and_applies_cv_limits(monkeypatch):
    composer, builder = _composer_for_tuning(monkeypatch, composing_minutes=33, single_fold_seconds=43,
                                             cv_seconds=215)
    pipeline = Mock()
    pipeline.nodes = [Mock()]
    tuner = builder.build.return_value

    assert composer.tune_final_pipeline(Mock(), pipeline) is tuner.tune.return_value
    tuner.tune.assert_called_once_with(pipeline)
    builder.with_cv_folds.assert_called_once_with(3)
    assert builder.with_evaluation_time_constraint.call_args.args[0] is not None
    assert builder.with_timeout.call_args_list[-1].args[0] < timedelta(minutes=16)


def test_expensive_evolution_keeps_cv_but_reduces_folds(monkeypatch):
    from fedot.api.api_utils import api_composer
    from fedot.api.time import ApiTime

    values = {'cv_folds': 5, 'pop_size': 10}
    params = MagicMock()
    params.data = values
    params.n_jobs = 8
    params.get.side_effect = lambda key, default=None: {
        'available_operations': ['logit', 'lgbm'], 'preset': 'best_quality', 'with_tuning': True, **values,
    }.get(key, default)
    params.__getitem__.side_effect = values.__getitem__
    params.__setitem__.side_effect = values.__setitem__
    composer = api_composer.ApiComposer(params, ['roc_auc'])
    composer.timer = ApiTime(time_for_automl=54, with_tuning=True)

    @contextmanager
    def timed_assumption_fit(n_folds):
        yield
        composer.timer.assumption_fit_spend_time_single_fold = timedelta(seconds=81)
        composer.timer.assumption_fit_spend_time = timedelta(seconds=81 * n_folds)

    composer.timer.launch_assumption_fit = timed_assumption_fit
    assumptions = Mock()
    assumptions.propose_assumptions.return_value = [Mock()]
    assumptions.propose_preset.return_value = 'best_quality'
    monkeypatch.setattr(api_composer, 'AssumptionsHandler', Mock(return_value=assumptions))

    composer.propose_and_fit_initial_assumption(Mock())

    assert values['cv_folds'] == 3
    assert values['pop_size'] < 10
    assert composer.timer.assumption_fit_spend_time == timedelta(seconds=243)
    assert composer.composition_evaluation_timeout == timedelta(seconds=777.6)
    assert composer.timer.timeout_for_composing == 21.6


def test_evolution_without_valid_graph_falls_back_to_fitted_assumption(monkeypatch):
    from fedot.api.api_utils import api_composer
    from fedot.api.time import ApiTime

    params = Mock()
    params.get.side_effect = lambda key, default=None: {'pop_size': 10, 'with_tuning': False}.get(key, default)
    params.n_jobs = 8
    composer = api_composer.ApiComposer(params, ['roc_auc'])
    composer.timer = ApiTime(time_for_automl=54, with_tuning=False)
    composer.timer.assumption_fit_spend_time = timedelta(seconds=1)

    gp_composer = Mock()
    gp_composer.compose_pipeline_with_tensor_data.return_value = None
    gp_composer.best_models = []
    builder = _chained_composer_builder(gp_composer)
    monkeypatch.setattr(api_composer, 'ComposerBuilder', Mock(return_value=builder))

    fitted = Mock()
    pipeline, candidates, result_composer = composer.compose_pipeline(Mock(), [fitted], fitted, Mock())
    assert pipeline is fitted
    assert candidates == [fitted]
    assert result_composer is gp_composer


def _chained_composer_builder(gp_composer):
    builder = Mock()
    for method in ('with_requirements', 'with_initial_pipelines', 'with_optimizer', 'with_optimizer_params',
                   'with_metrics', 'with_cache', 'with_graph_generation_param'):
        getattr(builder, method).return_value = builder
    builder.build.return_value = gp_composer
    return builder
