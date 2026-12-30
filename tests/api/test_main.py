from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from dataclasses import replace

import fedot.api.main as main_module
from fedot import Fedot
from fedot.api.sampling_stage.config import SamplingChunkingConfig
from fedot.core.data.input_data.data import OutputData
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.data.common.enums import StateEnum
from fedot.core.pipelines.ensembling.config import ChunkedEnsembleConfig, EnsembleMethod
from fedot.core.pipelines.ensembling.pipeline_ensemble import PipelineEnsemble
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams
from fedot.validation.errors import FedotValidationError


class _StubPipeline(Pipeline):
    def __init__(self):
        super().__init__()
        self.calls = []

    def predict(self, tensor_data, output_mode='default', predictions_cache=None, fold_id=None):
        self.calls.append(('predict', output_mode))
        if isinstance(tensor_data, TensorData):
            return replace(
                tensor_data,
                predict=torch.tensor([[0.2, 0.8], [0.7, 0.3]]),
            )
        return OutputData(
            idx=np.arange(2),
            predict=np.array([[0.2, 0.8], [0.7, 0.3]]),
            target=None,
            task=Task(TaskTypesEnum.classification),
            data_type=DataTypesEnum.table,
        )


def _minimal_tensordata_for_predict() -> TensorData:
    """Minimal TensorData in predict state for facade tests (bridge + pipeline receive real TensorData)."""
    return TensorData(
        state=StateEnum.PREDICT,
        features=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        idx=np.array([0, 1]),
        target=None,
    )


def _minimal_tensordata_for_fit() -> TensorData:
    """Minimal TensorData in fit state for predefined fit / tune facade tests."""
    return TensorData(
        state=StateEnum.FIT,
        features=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        idx=np.array([0, 1]),
        target=torch.tensor([0, 1]),
    )


def _tensor_metric_data(target_size: int = 5) -> TensorData:
    """Minimal TensorData for get_metrics facade tests."""
    return TensorData(
        state=StateEnum.FIT,
        features=torch.arange(target_size * 2, dtype=torch.float32).reshape(target_size, 2),
        target=torch.arange(target_size),
        task=Task(TaskTypesEnum.classification),
        data_type=DataTypesEnum.tabular,
        idx=np.arange(target_size),
    )


def _minimal_tensordata_ts_predict() -> TensorData:
    """Minimal TensorData for TS forecast-style facade tests."""
    return TensorData(
        state=StateEnum.PREDICT,
        features=np.array([[1.0], [2.0]], dtype=np.float32),
        task=Task(TaskTypesEnum.ts_forecasting,
                  TsForecastingParams(forecast_length=2)),
        data_type=DataTypesEnum.ts,
        idx=np.array([0, 1]),
        target=None,
    )


def test_main_facade_raises_not_fitted_errors_for_predictive_methods():
    model = Fedot(problem='classification')

    with pytest.raises(ValueError, match='Model not fitted yet'):
        model.predict(tensor_data=_minimal_tensordata_for_predict())

    with pytest.raises(ValueError, match='Model not fitted yet'):
        model.tune()

    with pytest.raises(FedotValidationError, match='Pipeline is not fitted yet'):
        model.get_metrics(tensor_data=_minimal_tensordata_for_predict())

    with pytest.raises(ValueError, match='Model not fitted yet'):
        model.return_report()


def test_main_facade_predict_proba_rejects_non_classification_tasks():
    model = Fedot(problem='regression')
    model.current_pipeline = object()

    with pytest.raises(ValueError, match='Probabilities of predictions are available only for classification'):
        model.predict_proba(tensor_data=_minimal_tensordata_for_predict())


@pytest.mark.parametrize('probs_for_all_classes, expected_mode', [(True, 'full_probs'), (False, 'probs')])
def test_main_facade_predict_proba_passes_tensor_data_to_pipeline(probs_for_all_classes, expected_mode):
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()
    tensor_data = _minimal_tensordata_for_predict()

    probabilities = model.predict_proba(tensor_data=tensor_data, probs_for_all_classes=probs_for_all_classes)

    assert model.current_pipeline.calls == [('predict', expected_mode)]
    assert model.test_data is tensor_data
    torch.testing.assert_close(probabilities, torch.tensor([[0.2, 0.8], [0.7, 0.3]]))


def test_main_facade_predict_proba_saves_tensor_prediction(tmp_path):
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()
    path = tmp_path / 'proba.csv'

    model.predict_proba(tensor_data=_minimal_tensordata_for_predict(), path_to_save=path)

    saved = pd.read_csv(path)
    assert saved['Index'].tolist() == [0, 1]
    assert saved['Prediction'].tolist() == ['[0.20000000298023224, 0.800000011920929]',
                                            '[0.699999988079071, 0.30000001192092896]']


def test_main_facade_predict_skips_shared_auto_preprocessing_for_pipeline_ensemble():
    model = Fedot(problem='classification')
    model.current_pipeline = PipelineEnsemble(
        pipelines=[_StubPipeline()],
        validation_metric='f1',
    )
    tensor_data = _minimal_tensordata_for_predict()
    captured = {}

    def fake_define_predictions(**kwargs):
        captured.update(kwargs)
        return replace(
            kwargs['test_data'],
            predict=torch.tensor([0.0, 1.0]),
        )

    model.data_processor.define_predictions = fake_define_predictions

    def fail_transform(*args, **kwargs):
        raise AssertionError('Shared API preprocessing must not run for PipelineEnsemble predict path.')

    model.data_processor.transform = fail_transform

    prediction = model.predict(tensor_data=tensor_data)

    assert prediction.predict.shape == (2,)
    assert captured['test_data'] is tensor_data


def test_log_applied_sampling_config_reports_full_applied_config():
    model = Fedot(problem='classification')
    captured = {'info': [], 'warning': []}
    model.log.info = captured['info'].append
    model.log.warning = captured['warning'].append

    model._log_applied_config(
        SamplingChunkingConfig(
            strategy_kind='chunking',
            strategy='rmt',
            strategy_params={'n_partitions': 4},
            random_state=7,
        ),
        label='sampling',
    )

    assert captured['info'] == [
        "Applied sampling config: {'strategy_kind': 'chunking', 'provider': 'sampling_zoo', "
        "'strategy': 'rmt', 'strategy_params': {'n_partitions': 4}, 'cap_max_timeout_share': 0.35, "
        "'min_automl_time_minutes': 0.1, 'infinite_timeout_cap_minutes': 5.0, 'random_state': 7}"
    ]
    assert captured['warning'] == []


def test_log_applied_chunked_ensemble_config_reports_full_applied_config():
    model = Fedot(problem='classification')
    captured = {'info': [], 'warning': []}
    model.log.info = captured['info'].append
    model.log.warning = captured['warning'].append

    config = ChunkedEnsembleConfig(
        validation_size=0.3,
        validation_split_seed=11,
        ensemble_method=EnsembleMethod.weighted,
        ensemble_params={'temperature': 0.5},
        batch_size=2048,
        min_successful_chunks=2,
    )
    model._log_applied_config(config, label='chunked ensemble')

    assert captured['info'] == [f'Applied chunked ensemble config: {config.to_dict()}']
    assert captured['warning'] == []


def test_main_facade_forecast_requires_time_series_task():
    model = Fedot(problem='classification')
    model.current_pipeline = object()

    with pytest.raises(ValueError, match='Forecasting can be used only for the time series'):
        model.forecast(tensor_data=_minimal_tensordata_ts_predict())


def test_main_facade_predict_uses_tensor_pipeline_entrypoint():
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()

    prediction = model.predict(tensor_data=_minimal_tensordata_for_predict())

    assert prediction.predict.shape == (2, 2)
    assert model.current_pipeline.calls == [('predict', 'default')]


def test_main_facade_fit_uses_predefined_runtime_path(monkeypatch):
    model = Fedot(problem='classification')
    tensor_data = _minimal_tensordata_for_fit()

    class FakePredefinedModel:
        def __init__(self, predefined_model, data, log, use_optional_preprocessing=True, n_jobs=1):
            assert predefined_model == 'logit'
            assert data is tensor_data

        def fit(self):
            return _StubPipeline()

    monkeypatch.setattr('fedot.api.main.PredefinedModel', FakePredefinedModel)

    pipeline = model.fit(
        tensor_data=tensor_data, predefined_model='logit')

    assert isinstance(pipeline, _StubPipeline)


def test_main_facade_fit_stores_train_data(monkeypatch):
    model = Fedot(problem='classification')
    tensor_data = _minimal_tensordata_for_fit()

    class FakePredefinedModel:
        def __init__(self, predefined_model, data, log, use_optional_preprocessing=True, n_jobs=1):
            pass

        def fit(self):
            return _StubPipeline()

    monkeypatch.setattr('fedot.api.main.PredefinedModel', FakePredefinedModel)
    monkeypatch.setattr('fedot.api.main.graph_structure',
                        lambda pipeline: 'pipeline-structure')

    pipeline = model.fit(
        tensor_data=tensor_data, predefined_model='logit')

    assert isinstance(pipeline, _StubPipeline)
    assert model.train_data is tensor_data
    assert np.array_equal(model.target, tensor_data.target)


def test_main_facade_predict_stores_tensor_test_data():
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()
    tensor_data = _minimal_tensordata_for_predict()

    model.predict(tensor_data=tensor_data)

    assert model.test_data is tensor_data


def test_main_facade_tune_uses_tensor_tuner_runtime_path(monkeypatch):
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()
    model.train_data = _minimal_tensordata_for_fit()
    captured = {}

    class FakeTunedPipeline(_StubPipeline):
        def fit(self, tensor_data):
            captured['refit_tensor_data'] = tensor_data

    class FakeTuner:
        was_tuned = True

        def tune(self, pipeline, show_progress=False):
            captured['tune_pipeline'] = pipeline
            captured['show_progress'] = show_progress
            return FakeTunedPipeline()

    class FakeBuilder:
        def __init__(self, task):
            captured['task'] = task

        def with_tuner(self, tuner):
            captured['tuner_class'] = tuner
            return self

        def with_evaluation_mode(self, evaluation_mode):
            captured['evaluation_mode'] = evaluation_mode
            return self

        def with_cv_folds(self, cv_folds):
            captured['cv_folds'] = cv_folds
            return self

        def with_n_jobs(self, n_jobs):
            captured['n_jobs'] = n_jobs
            return self

        def with_metric(self, metric):
            captured['metric'] = metric
            return self

        def with_iterations(self, iterations):
            captured['iterations'] = iterations
            return self

        def with_timeout(self, timeout):
            captured['timeout'] = timeout
            return self

        def with_random_seed(self, random_seed):
            captured['random_seed'] = random_seed
            return self

        def with_history(self, history):
            captured['history'] = history
            return self

        def build(self, tensor_data):
            captured['tensor_data'] = tensor_data
            return FakeTuner()

    monkeypatch.setattr('fedot.api.main.TunerBuilder', FakeBuilder)

    tensor_data = _minimal_tensordata_for_fit()
    result = model.tune(
        tensor_data=tensor_data,
        metric_name='roc_auc',
        iterations=5,
        timeout=2.5,
        cv_folds=3,
        n_jobs=4,
        show_progress=True,
    )

    assert isinstance(result, FakeTunedPipeline)
    assert captured['tensor_data'] is tensor_data
    assert captured['cv_folds'] == 3
    assert captured['n_jobs'] == 4
    assert captured['evaluation_mode'] == 'default'
    assert captured['metric'] == 'roc_auc'
    assert captured['iterations'] == 5
    assert captured['timeout'] == 2.5
    assert captured['random_seed'] == 42
    assert captured['history'] is model.history
    assert captured['show_progress'] is True
    assert captured['tune_pipeline'].__class__ is _StubPipeline
    assert captured['refit_tensor_data'] is model.train_data
    assert model.api_composer.was_tuned is True

    model.tune()

    assert captured['tensor_data'] is model.train_data


@pytest.mark.parametrize('use_train_data', [True, False])
def test_main_facade_explain_passes_tensor_data(monkeypatch, use_train_data):
    model = Fedot(problem='classification')
    model.current_pipeline = _StubPipeline()
    model.train_data = _minimal_tensordata_for_fit()
    tensor_data = None if use_train_data else _minimal_tensordata_for_predict()
    captured = {}

    def fake_explain_pipeline(pipeline, data, method, visualization, **kwargs):
        captured.update(pipeline=pipeline, data=data, method=method, visualization=visualization, kwargs=kwargs)
        return 'explainer'

    monkeypatch.setattr('fedot.api.main.explain_pipeline', fake_explain_pipeline)

    result = model.explain(tensor_data, method='surrogate_dt', visualization=False, max_depth=3)

    assert result == 'explainer'
    assert captured['pipeline'] is model.current_pipeline
    assert captured['data'] is (model.train_data if use_train_data else tensor_data)
    assert captured['method'] == 'surrogate_dt'
    assert captured['visualization'] is False
    assert captured['kwargs'] == {'max_depth': 3}


def test_main_facade_forecast_uses_legacy_conversion_boundary(monkeypatch):
    model = Fedot(problem='ts_forecasting',
                  task_params=TsForecastingParams(forecast_length=2))
    model.current_pipeline = object()
    model.train_data = type('TrainData', (), {
        'task': Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(forecast_length=2))
    })()
    stored_test_data = type('TestData', (), {'target': np.array([1.0, 2.0])})()
    model.data_processor.to_input_data = lambda tensor_data: stored_test_data
    captured = {}

    def fake_out_of_sample_ts_forecast(pipeline, test_data, horizon):
        captured['pipeline'] = pipeline
        captured['test_data'] = test_data
        captured['horizon'] = horizon
        return np.array([10.0, 11.0, 12.0])

    def fake_convert_forecast_to_output(test_data, predict):
        captured['converted_test_data'] = test_data
        captured['predict'] = predict
        return OutputData(
            idx=np.arange(len(predict)),
            predict=predict,
            target=None,
            task=Task(TaskTypesEnum.ts_forecasting,
                      TsForecastingParams(forecast_length=2)),
            data_type=DataTypesEnum.ts,
        )

    monkeypatch.setattr(
        'fedot.api.main.out_of_sample_ts_forecast', fake_out_of_sample_ts_forecast)
    monkeypatch.setattr(
        'fedot.api.main.convert_forecast_to_output', fake_convert_forecast_to_output)

    result = model.forecast(
        tensor_data=_minimal_tensordata_ts_predict(), horizon=3)

    assert np.array_equal(result, np.array([10.0, 11.0, 12.0]))
    assert model.test_data is stored_test_data
    assert model.test_data.target is None
    assert captured['pipeline'] is model.current_pipeline
    assert captured['test_data'] is stored_test_data
    assert captured['converted_test_data'] is stored_test_data
    assert captured['horizon'] == 3
    assert np.array_equal(captured['predict'], np.array([10.0, 11.0, 12.0]))


def test_main_facade_forecast_reuses_forecast_validation():
    model = Fedot(problem='classification')
    model.current_pipeline = object()

    with pytest.raises(ValueError, match='Forecasting can be used only for the time series'):
        model.forecast(tensor_data=_minimal_tensordata_ts_predict())


def test_main_facade_get_metrics_uses_validation_plan(monkeypatch):
    captured = {}

    class FakeObjectiveEvaluate:
        def __init__(self, objective, data_producer, validation_blocks=None, eval_n_jobs=1, do_unfit=True):
            captured['objective'] = objective
            captured['data_producer'] = data_producer
            captured['validation_blocks'] = validation_blocks
            captured['eval_n_jobs'] = eval_n_jobs
            captured['do_unfit'] = do_unfit

        def evaluate(self, pipeline):
            captured['pipeline'] = pipeline
            captured['produced_data'] = next(captured['data_producer']())
            return SimpleNamespace(values=(-0.87654,))

    monkeypatch.setattr(
        main_module, 'PipelineObjectiveEvaluateWithTensorData', FakeObjectiveEvaluate)
    monkeypatch.setattr(
        main_module, 'MetricsObjective', lambda metrics: ('objective', metrics))

    model = Fedot.__new__(Fedot)
    model.current_pipeline = 'pipeline'
    model.metrics = ['accuracy']
    model._is_in_sample_prediction = True
    model.params = SimpleNamespace(n_jobs=2)
    model.train_data = _tensor_metric_data(target_size=3)
    previous_test_data = _tensor_metric_data(target_size=3)
    model.test_data = previous_test_data
    model.prediction = None

    tensor_data = _tensor_metric_data(target_size=5)
    expected_target = tensor_data.target.clone()
    metrics = Fedot.get_metrics(
        model,
        tensor_data=tensor_data,
        metric_names='f1',
        in_sample=False,
        validation_blocks=10,
        rounding_order=2,
    )

    assert metrics == {'f1': 0.88}
    assert captured['objective'] == ('objective', ['f1'])
    assert captured['validation_blocks'] is None
    assert captured['eval_n_jobs'] == 2
    assert captured['do_unfit'] is False
    assert captured['pipeline'] == 'pipeline'
    assert captured['produced_data'][0] is model.train_data
    assert captured['produced_data'][1] is tensor_data
    assert model.test_data is tensor_data
    torch.testing.assert_close(tensor_data.target, expected_target)
    torch.testing.assert_close(previous_test_data.target, torch.arange(3))


def test_main_facade_get_metrics_keeps_sign_of_negative_r2():
    def regression_data(target):
        features = torch.linspace(0, 1, 20).reshape(-1, 1)
        return TensorData(state=StateEnum.FIT, features=features, target=target(features).reshape(-1),
                          task=Task(TaskTypesEnum.regression), data_type=DataTypesEnum.tabular, idx=np.arange(20))

    train_data = regression_data(lambda x: x)
    pipeline = Pipeline(PipelineNode('linear'))
    pipeline.fit(train_data)
    test_data = regression_data(lambda x: -x)
    model = Fedot.__new__(Fedot)
    model.current_pipeline = pipeline
    model.metrics = ['r2', 'rmse']
    model._is_in_sample_prediction = False
    model.params = SimpleNamespace(n_jobs=1)
    model.train_data = train_data
    model.test_data = None
    model.prediction = SimpleNamespace(predict=torch.zeros(20))

    metrics = Fedot.get_metrics(model, tensor_data=test_data)

    assert metrics['r2'] < 0
    assert metrics['rmse'] > 0


def test_main_facade_final_fit_refits_on_original_train_data_without_copy():
    model = Fedot(problem='classification')
    model.train_data = _minimal_tensordata_for_fit()
    original_features = model.train_data.features.clone()
    fitted_with = []

    class RecordingPipeline(_StubPipeline):
        def fit(self, tensor_data, n_jobs=1, time_constraint=None):
            fitted_with.append(tensor_data)

    model.current_pipeline = RecordingPipeline()
    model.history = SimpleNamespace(is_empty=lambda: False)
    model.params.composer_requirements = SimpleNamespace(max_graph_fit_time=None)
    fit_context = main_module.FitDataContext(
        recommendations_for_data=None,
        sampling_stage_plan=None,
        chunked_ensemble_plan=None,
        ensemble_validation_data=None,
        class_representatives=None,
    )

    model._finalize_fit_model_if_required(fit_context=fit_context, predefined_model=None)

    assert len(fitted_with) == 1 and fitted_with[0] is model.train_data
    torch.testing.assert_close(model.train_data.features, original_features)


class _FinalFitPipeline(Pipeline):
    """Fitted like the initial assumption; its full-data fit can time out."""

    def __init__(self, fitted=True, times_out=False):
        super().__init__(PipelineNode('rf'))
        self.nodes[0].fitted_operation = object() if fitted else None
        self.times_out = times_out
        self.fit_calls = []

    def fit(self, tensor_data, n_jobs=1, time_constraint=None):
        self.fit_calls.append((self.is_fitted, time_constraint))
        if self.times_out:
            raise TimeoutError('expired')
        self.nodes[0].fitted_operation = object()


def _final_fit(model, pipeline, was_tuned, fallback=None, history=None):
    from datetime import timedelta

    model.train_data = _minimal_tensordata_for_fit()
    model.current_pipeline = pipeline
    model.history = history
    model.params.composer_requirements = SimpleNamespace(max_graph_fit_time=timedelta(seconds=37))
    model.api_composer.was_tuned = was_tuned
    model.api_composer.fitted_initial_assumption = fallback
    fit_context = main_module.FitDataContext(None, None, None, None, None)
    model._finalize_fit_model_if_required(fit_context=fit_context, predefined_model=None)


def test_untuned_fitted_pipeline_is_refitted_from_scratch_with_the_pipeline_fit_limit():
    from datetime import timedelta

    model = Fedot(problem='classification')
    pipeline = _FinalFitPipeline()
    _final_fit(model, pipeline, was_tuned=False)

    assert pipeline.fit_calls == [(False, timedelta(seconds=37))]
    assert model.current_pipeline is pipeline and pipeline.is_fitted


def test_tuned_fitted_pipeline_without_history_is_kept():
    model = Fedot(problem='classification')
    pipeline = _FinalFitPipeline()
    _final_fit(model, pipeline, was_tuned=True)

    assert pipeline.fit_calls == []


def test_final_fit_timeout_restores_the_split_fit_of_the_same_pipeline():
    model = Fedot(problem='classification')
    pipeline = _FinalFitPipeline(times_out=True)
    split_fit = pipeline.nodes[0].fitted_operation
    _final_fit(model, pipeline, was_tuned=False)

    assert model.current_pipeline is pipeline
    assert pipeline.nodes[0].fitted_operation is split_fit


def test_final_fit_timeout_of_an_evolved_pipeline_uses_the_fitted_initial_assumption():
    model = Fedot(problem='classification')
    fallback = _FinalFitPipeline()
    history = SimpleNamespace(is_empty=lambda: False)
    _final_fit(model, _FinalFitPipeline(fitted=False, times_out=True), was_tuned=True,
               fallback=fallback, history=history)

    assert model.current_pipeline is fallback
    assert model.best_models == (fallback,)
    with pytest.raises(TimeoutError):
        _final_fit(model, _FinalFitPipeline(fitted=False, times_out=True), was_tuned=True, history=history)



def test_final_fit_uses_the_final_rows_of_the_run_plan():
    model = Fedot(problem='classification')
    final_rows = _minimal_tensordata_for_fit()
    model._final_fit_data = final_rows
    fitted_with = []
    pipeline = _FinalFitPipeline()
    pipeline.fit = lambda tensor_data, **kwargs: fitted_with.append(tensor_data)
    _final_fit(model, pipeline, was_tuned=True)

    assert fitted_with == [final_rows]


def test_fit_resolves_a_planner_and_keeps_explicit_parameters(monkeypatch):
    from fedot.api.automl_plan import AutoMLPlan, SamplingPlan, SearchPlan

    profiles = []

    def planner(profile):
        profiles.append(profile)
        return AutoMLPlan(search=SearchPlan(cv_folds=2, pop_size=7), sampling=SamplingPlan(rows=1, final_rows=2),
                          source='test')

    model = Fedot(problem='classification', pop_size=5, automl_plan=planner)
    monkeypatch.setattr(model, '_fit_with_plan', lambda predefined_model: model.train_data)
    tensor_data = _minimal_tensordata_for_fit()
    search_rows = model.fit(tensor_data)

    assert profiles == [model.data_profile] and model.data_profile.rows == 2
    assert model.applied_plan.source == 'test'
    assert model.params.get('cv_folds') == 2 and model.params.get('pop_size') == 5
    # Both classes have one row each, so the search sample keeps them whole.
    assert search_rows is not tensor_data and len(search_rows.features) == 2
    assert model._final_fit_data is None

@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_predict_prepares_raw_features_like_training_data_and_rejects_foreign_data(backend):
    from fedot import create_data
    features = pd.DataFrame({'num': [1., 2., 3., 4., 5., 6., 7., 8.], 'city': list('abababab')})
    target = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    train = create_data(features, target=target, backend=backend, use_cache=False)
    model = Fedot(problem='classification')
    model.fit(train, predefined_model='logit')

    raw = model.predict(features[features.city == 'b'])
    prepared = model.predict(create_data(features[features.city == 'b'], from_data=train))

    assert raw.predict.device.type == backend
    assert torch.equal(raw.predict, prepared.predict)
    with pytest.raises(ValueError, match='from_data=train_data'):
        model.predict(create_data(features[features.city == 'b'], use_cache=False))


def test_saved_model_predicts_raw_features_after_load_and_keeps_the_trace_check(tmp_path):
    from fedot import create_data
    features = pd.DataFrame({'num': [1., 2., 3., 4., 5., 6., 7., 8.], 'city': list('abababab')})
    train = create_data(features, target=np.array([0, 1, 0, 1, 0, 1, 0, 1]), use_cache=False)
    model = Fedot(problem='classification')
    model.fit(train, predefined_model='logit')
    expected = model.predict(features).predict
    model.save(tmp_path / 'model')

    loaded = Fedot(problem='classification')
    loaded.load(tmp_path / 'model')

    assert torch.equal(loaded.predict(features).predict, expected)
    with pytest.raises(ValueError, match='from_data=train_data'):
        loaded.predict(create_data(features, use_cache=False))


def test_pipeline_saved_without_fedot_predicts_only_prepared_data(tmp_path):
    from fedot import create_data
    features = pd.DataFrame({'num': [1., 2., 3., 4., 5., 6., 7., 8.], 'city': list('abababab')})
    train = create_data(features, target=np.array([0, 1, 0, 1, 0, 1, 0, 1]), use_cache=False)
    model = Fedot(problem='classification')
    model.fit(train, predefined_model='logit')
    model.current_pipeline.save(tmp_path / 'pipeline', create_subdir=False)

    loaded = Fedot(problem='classification')
    loaded.load(tmp_path / 'pipeline')

    assert loaded.predict(create_data(features, from_data=train)).predict.shape == (8,)
    with pytest.raises(ValueError, match='training data preparation'):
        loaded.predict(features)


@pytest.mark.parametrize('labels', [np.array([3, 5] * 4), np.array(['x', 'y'] * 4)])
def test_predict_returns_labels_like_the_training_labels(labels):
    from fedot import create_data
    features = pd.DataFrame({'num': [1., 2., 3., 4., 5., 6., 7., 8.], 'city': list('abababab')})
    model = Fedot(problem='classification')
    model.fit(create_data(features, target=labels, use_cache=False), predefined_model='logit')

    prediction = model.predict(features).predict

    if labels.dtype.kind == 'i':
        assert prediction.dtype == torch.int64
        assert set(prediction.tolist()) <= {3, 5}
    else:
        assert set(prediction.tolist()) <= {'x', 'y'}
