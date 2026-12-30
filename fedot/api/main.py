import logging
import pickle
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from golem.core.dag.graph_utils import graph_structure
from golem.core.log import Log, default_log
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from golem.core.tuning.simultaneous import SimultaneousTuner
from golem.utilities.data_structures import ensure_wrapped_in_sequence
from golem.visualisation.opt_viz_extra import visualise_pareto

from fedot.api.api_utils.api_composer import ApiComposer
from fedot.api.api_utils.api_run_planner import (
    FinalFitAction,
    ChunkedEnsemblePlan,
    SamplingStagePlan,
    plan_chunked_ensemble,
    plan_final_fit,
    plan_sampling_stage,
)
from fedot.api.api_utils.api_service_rules import (
    build_explain_plan,
    build_forecast_plan,
    build_metrics_validation_plan,
    build_predict_plan,
    build_predict_proba_plan,
    build_tune_execution_plan,
    resolve_forecast_horizon,
    train_preparation_path,
)
from fedot.api.api_utils.api_data import ApiDataProcessor
from fedot.api.api_utils.api_data_rules import check_prediction_data_preparation
from fedot.api.api_utils.data_definition import FeaturesType, TargetType
from fedot.api.api_utils.input_analyser import InputAnalyser
from fedot.api.api_utils.params import ApiParams
from fedot.api.api_utils.predefined_model import PredefinedModel
from fedot.api.api_utils.automl_plan_rules import profile_data
from fedot.api.automl_plan import DEFAULT_PLAN, AutoMLPlan, DataProfile, Planner, sample_rows, use_plan
from fedot.api.sampling_stage.config import SamplingChunkingConfig
from fedot.api.sampling_stage.executor import SamplingStageExecutor
from fedot.core.constants import DEFAULT_API_TIMEOUT_MINUTES, DEFAULT_TUNING_ITERATIONS_NUMBER
from fedot.core.data.input_data.data import InputData, InputDataList, OutputData, PathType
from fedot.core.data.multimodal.multi_modal import MultiModalData
from fedot.core.data.visualisation import plot_biplot, plot_forecast, plot_roc_auc
from fedot.core.optimisers.objective import PipelineObjectiveEvaluateWithTensorData
from fedot.core.optimisers.objective.metrics_objective import MetricsObjective
from fedot.core.pipelines.ensembling.config import ChunkedEnsembleConfig
from fedot.core.pipelines.ensembling.pipeline_ensemble import PipelineEnsemble
from fedot.core.pipelines.ensembling.routing import SamplingRoutingContext
from fedot.core.pipelines.ensembling.utils import prepare_chunked_ensemble_validation
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.ts_wrappers import convert_forecast_to_output, out_of_sample_ts_forecast
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.metrics_repository import MetricCallable, MetricsRepository
from fedot.core.repository.tasks import TaskParams, TaskTypesEnum
from fedot.core.utils import set_random_seed
from fedot.explainability.explainer_template import Explainer
from fedot.explainability.explainers import explain_pipeline
from fedot.remote.remote_evaluator import RemoteEvaluator
from fedot.utilities.composer_timer import fedot_composer_timer
from fedot.utilities.define_metric_by_task import MetricByTask
from fedot.utilities.memory import MemoryAnalytics
from fedot.utilities.project_import_export import export_project_to_zip, import_project_from_zip
from fedot.core.data.tensor_data.contracts import TrainingPreparation
from fedot.core.data.tensor_data.tensor_data import TensorData


NOT_FITTED_ERR_MSG = 'Model not fitted yet'


@dataclass(frozen=True)
class FitDataContext:
    """Planning artefacts prepared before fitting starts and reused across fit stages."""

    recommendations_for_data: Optional[dict]
    sampling_stage_plan: SamplingStagePlan
    chunked_ensemble_plan: ChunkedEnsemblePlan
    ensemble_validation_data: Optional[InputData]
    class_representatives: Optional[dict]


class Fedot:
    """ The main class for FEDOT AutoML API.

    Alternatively, may be initialized using the class :class:`~fedot.api.builder.FedotBuilder`,
    where all the optional AutoML parameters are documented and separated by meaning.

    Args:
        problem: name of the modelling problem to solve.
            .. details:: Possible options:

                - ``classification`` -> for classification task
                - ``regression`` -> for regression task
                - ``ts_forecasting`` -> for time series forecasting task

        timeout: time for model design (in minutes): ``None`` or ``-1`` means infinite time.
        task_params: additional parameters of the task.
        seed: value for a fixed random seed.
        logging_level: logging levels are the same as in
            `built-in logging library <https://docs.python.org/3/library/logging.html>`_.

            .. details:: Possible options:

                - ``50`` -> critical
                - ``40`` -> error
                - ``30`` -> warning
                - ``20`` -> info
                - ``10`` -> debug
                - ``0`` -> nonset

        safe_mode: if set ``True`` it will cut large datasets to prevent memory overflow and use label encoder
            instead of OneHot encoder if summary cardinality of categorical features is high.
            Default value is ``False``.

        gpu_jobs: concurrent CUDA workers for CPU-resident tabular CV search. Defaults to 0.

        n_jobs: num of ``n_jobs`` for parallelization (set to ``-1`` to use all cpu's). Defaults to ``-1``.

        use_cache: whether TensorData / caching helpers may use disk cache. Defaults to ``True``.

        automl_plan: experimental run plan (:class:`~fedot.api.automl_plan.AutoMLPlan`) or a planner that builds
            it from the :class:`~fedot.api.automl_plan.DataProfile` of the training data, for example
            :func:`~fedot.api.api_utils.automl_plan_rules.suggest_plan`. Explicit Fedot parameters take
            precedence over the parameters of the plan. Defaults to the built-in rules.

        composer_tuner_params: Additional optional parameters. See their documentation at the methods of
            :class:`~fedot.api.builder.FedotBuilder`.

            ``tensor_data_config`` is a dictionary of options for
            :func:`~fedot.api.create_data.create_data` /
            :class:`~fedot.core.data.tensor_data.tensor_data_creator.TensorDataCreator`
            (for example ``backend_name``, ``use_cache``, ``encoding_strategy``,
            ``custom_strategy``, ``data_type``, ``ts_orientation``). It is validated
            during initialization and stored on :attr:`~fedot.api.api_utils.params.ApiParams.tensor_data_config`.
            Prefer :meth:`create_data` (or the module-level :func:`~fedot.api.create_data.create_data`)
            to build :class:`~fedot.core.data.tensor_data.tensor_data.TensorData` before
            :meth:`fit` / :meth:`predict`.
    """

    def __init__(self,
                 problem: str,
                 timeout: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES,
                 task_params: TaskParams = None,
                 seed: Optional[int] = None,
                 logging_level: int = logging.ERROR,
                 safe_mode: bool = False,
                 n_jobs: int = -1,
                 use_cache: bool = True,
                 automl_plan: Union[AutoMLPlan, Planner, None] = None,
                 **composer_tuner_params
                 ):

        set_random_seed(seed)
        self.log = self._init_logger(logging_level)
        self.use_cache = use_cache
        self.automl_plan = automl_plan or DEFAULT_PLAN
        self._explicit_params = frozenset(composer_tuner_params)
        self._plan_seed = 42 if seed is None else seed
        # Profile and plan of the last fit; a meta-dataset records both with the result.
        self.data_profile: Optional[DataProfile] = None
        self.applied_plan: Optional[AutoMLPlan] = None
        # Rows of the final fit when the plan draws them separately from the search rows.
        self._final_fit_data: Optional[TensorData] = None

        # Attributes for dealing with metrics, data sources and hyperparameters
        self.params = ApiParams(composer_tuner_params, problem, task_params, n_jobs, timeout, seed)

        default_metrics = MetricByTask.get_default_quality_metrics(self.params.task.task_type)
        passed_metrics = self.params.get('metric')
        self.metrics = ensure_wrapped_in_sequence(passed_metrics) if passed_metrics else default_metrics

        self.api_composer = ApiComposer(self.params, self.metrics)

        # Initialize data processors for data preprocessing and preliminary data analysis
        self.data_processor = ApiDataProcessor(task=self.params.task)
        self.data_analyser = InputAnalyser(safe_mode=safe_mode)

        self.target: Optional[TargetType] = None
        self.prediction: Optional[TensorData] = None
        self._is_in_sample_prediction = True
        self.train_data: Optional[TensorData] = None
        # How predict prepares raw features and which prepared data it accepts; survives save/load
        self.train_preparation: Optional[TrainingPreparation] = None
        self.test_data: Optional[TensorData] = None

        # Outputs
        self.current_pipeline: Optional[Union[Pipeline, PipelineEnsemble]] = None
        self.best_models: Sequence[Union[Pipeline, Sequence[Pipeline]]] = ()
        self.history: Optional[Union[OptHistory, Sequence[OptHistory]]] = None
        self.sampling_stage_metadata: Optional[dict] = None
        self.sampling_routing_context: Optional[SamplingRoutingContext] = None

        fedot_composer_timer.reset_timer()

    def _init_remote_if_necessary(self, train_data: TensorData):
        remote = RemoteEvaluator()
        if remote.is_enabled and remote.remote_task_params is not None:
            task = self.params.task
            if task.task_type is TaskTypesEnum.ts_forecasting:
                task_str = (f'Task(TaskTypesEnum.ts_forecasting, '
                            f'TsForecastingParams(forecast_length={task.task_params.forecast_length}))')
            else:
                task_str = f'Task({str(task.task_type)})'
            remote.remote_task_params.task_type = task_str
            remote.remote_task_params.is_multi_modal = isinstance(train_data, MultiModalData)

    # TODO @artemlunev: should be refactored for TD
    def _apply_sampling_stage(self,
                              fit_context: FitDataContext,
                              train_data: Union[InputData, InputDataList]) -> Tuple[
                                  FitDataContext, Union[InputData, InputDataList]]:
        if fit_context.sampling_stage_plan.skip_metadata is not None:
            self.sampling_stage_metadata = fit_context.sampling_stage_plan.skip_metadata
            self.log.message('Composition for AtomizedModel currently unavailable')
            return fit_context, train_data

        if not fit_context.sampling_stage_plan.should_run_sampling_stage:
            return fit_context, train_data

        sampling_config = self.params.get('sampling_config')
        if sampling_config is None:
            return fit_context, train_data

        if not isinstance(train_data, InputData):
            raise ValueError('Sampling stage supports only InputData in V1.')

        self.log.message('Sampling stage started')
        executor = SamplingStageExecutor(
            sampling_config=sampling_config,
            task_type=self.params.task.task_type,
            total_timeout_minutes=self.params.timeout,
            log=self.log,
        )
        self._log_applied_config(
            config=executor.config,
            label='sampling',
        )
        stage_result = executor.execute(train_data)
        self.sampling_stage_metadata = stage_result.metadata
        # Routed/gated ensemble modes reuse the strategy predictor fitted by sampling_zoo.
        self.sampling_routing_context = stage_result.routing_context

        if self.params.timeout is not None:
            self.params.timeout = stage_result.updated_timeout_minutes

        self.log.message(
            f'Sampling stage finished. Rows: {stage_result.metadata["rows_before"]} -> '
            f'{stage_result.metadata["rows_after"]}. '
            f'Updated timeout: {self.params.timeout} min.'
        )
        return fit_context, stage_result.train_data

    def _log_applied_config(self, config: Any, label: str):
        config_payload = {
            field.name: (
                getattr(config, field.name).value
                if isinstance(getattr(config, field.name), Enum)
                else getattr(config, field.name)
            )
            for field in fields(config)
        }
        self.log.info(f'Applied {label} config: {config_payload}')

    def _finalize_fit_model_if_required(self,
                                        fit_context: FitDataContext,
                                        predefined_model: Union[str, Pipeline, None]):
        if predefined_model is not None and not isinstance(self.current_pipeline, PipelineEnsemble):
            return

        with fedot_composer_timer.launch_train_inference():
            final_fit_plan = plan_final_fit(
                history=self.history,
                pipeline_is_fitted=self.current_pipeline.is_fitted,
                is_pipeline_ensemble=isinstance(self.current_pipeline, PipelineEnsemble),
                was_tuned=self.api_composer.was_tuned,
                final_rows_differ=self._final_fit_data is not None,
            )
            if final_fit_plan.action is FinalFitAction.fit_pipeline_on_full_data:
                fitted_state = None
                if final_fit_plan.discard_fitted_state:
                    fitted_state = [(node, node.fitted_operation) for node in self.current_pipeline.nodes]
                    self.current_pipeline.unfit()
                try:
                    final_data = self.train_data if self._final_fit_data is None else self._final_fit_data
                    self._fit_final_pipeline(fit_context.recommendations_for_data, final_data)
                    self.log.message('Final pipeline was fitted')
                except TimeoutError as error:
                    self._recover_from_final_fit_timeout(error, fitted_state)
            elif final_fit_plan.action is FinalFitAction.finalize_ensemble:
                self._finalize_pipeline_ensemble(validation_data=fit_context.ensemble_validation_data)
                self.log.message('Pipeline ensemble was finalized')
            else:
                self.log.message('Already fitted initial pipeline is used')

    def _fit_final_pipeline(self, recommendations: Optional[dict], train_data: TensorData):
        """Refit on the full training data; pipeline fit does not mutate its TensorData input."""
        if recommendations is not None:
            # if data was cut we need to refit pipeline on full data
            self.data_processor.accept_and_apply_recommendations(train_data,
                                                                 {k: v for k, v in recommendations.items()
                                                                  if k != 'cut'})
        self.current_pipeline.fit(train_data, n_jobs=self.params.n_jobs,
                                  time_constraint=self.params.composer_requirements.max_graph_fit_time)

    def _recover_from_final_fit_timeout(self, error: TimeoutError, fitted_state: Optional[list]):
        """Keep a model fitted on a split when its full-data refit exceeds the pipeline fit limit.

        A timed fit never publishes partial state, so the saved state is still consistent.
        Otherwise, the fitted initial assumption replaces the pipeline.
        """
        if fitted_state:
            for node, fitted_operation in fitted_state:
                node.fitted_operation = fitted_operation
        else:
            fallback = self.api_composer.fitted_initial_assumption
            if fallback is None or not fallback.is_fitted:
                raise error
            self.current_pipeline = fallback
            self.best_models = (fallback,)
        self.log.warning(f'Final pipeline fit exceeded its time limit; the pipeline fitted on a part of the data '
                         f'is used instead. Original error: {error}')

    def _finalize_pipeline_ensemble(self, validation_data: Optional[InputData] = None):
        self.current_pipeline.finalize(validation_data=validation_data)

    def _prepare_fit_context(self) -> FitDataContext:

        with fedot_composer_timer.launch_data_definition('fit'):

            self.target = self.train_data.target
            self.params.update_available_operations_by_preset(self.train_data)

            recommendations_for_data = None
            _, recommendations_for_params = self.data_analyser.give_recommendations(
                input_data=self.train_data,
                input_params=self.params,
            )
            self.params.accept_and_apply_recommendations(
                input_data=self.train_data,
                recommendations=recommendations_for_params,
            )

            self._init_remote_if_necessary(self.train_data)

            # TODO romankuklo: add sampling stage and chunked ensemble for TD

            sampling_stage_plan = None
            chunked_ensemble_plan = ChunkedEnsemblePlan(
                should_use_chunked_ensemble=False,
                config=None,
                train_split_ratio=1.0,
                should_select_class_representatives=False,
                validation_split_seed=123,
            )
            ensemble_validation_data = None
            class_representatives = None

            self.data_analyser.warn_if_large_tensor_without_sampling(
                self.train_data,
                sampling_config_present=sampling_stage_plan,
            )
        return FitDataContext(
            recommendations_for_data=recommendations_for_data,
            sampling_stage_plan=sampling_stage_plan,
            chunked_ensemble_plan=chunked_ensemble_plan,
            ensemble_validation_data=ensemble_validation_data,
            class_representatives=class_representatives,
        )

    def _obtain_pipeline(self,
                         fit_context: FitDataContext,
                         predefined_model: Union[str, Pipeline, None]):
        # TODO: add other strategies here
        with fedot_composer_timer.launch_fitting():
            if predefined_model is not None:
                predefined = PredefinedModel(
                    predefined_model,
                    self.train_data,
                    self.log,
                    use_optional_preprocessing=self.params.get(
                        'use_optional_preprocessing', True),
                    n_jobs=self.params.n_jobs,
                )
                self.current_pipeline = predefined.fit()
                self.best_models = ()
                self.history = None
            else:
                self.current_pipeline, self.best_models, self.history = self.api_composer.obtain_model(
                    self.train_data,
                )

            if self.current_pipeline is None:
                raise ValueError('No models were found')

    def create_data(
        self,
        features,
        target=None,
        *,
        from_data: Union[TensorData, TrainingPreparation, None] = None,
        **options,
    ) -> TensorData:
        """
        Build :class:`~fedot.core.data.tensor_data.tensor_data.TensorData` using this
        model's ``problem`` and ``tensor_data_config``.

        Typical flow::

            train = model.create_data(X_train, target=y_train)
            model.fit(train)
            test = model.create_data(X_test, from_data=train)
            pred = model.predict(test)

        Args:
            features: Features matrix, dataframe, or path.
            target: Target values, or a column name (``str``) to extract from ``features``.
            from_data: Train :class:`TensorData` or :attr:`train_preparation` for predict-time creation
                (sets predict state and reuses ``trace_uuid``).
            **options: Extra creator options; override ``tensor_data_config`` keys.

        Returns:
            Prepared :class:`TensorData`.
        """
        from fedot.api.create_data import create_data as _create_data

        is_predict = from_data is not None
        trace_uuid = from_data.trace_uuid if from_data is not None else options.get('trace_uuid')
        request = self.params.prepare_creation(
            is_predict=is_predict,
            trace_uuid=trace_uuid if is_predict else None,
        )

        config_kwargs = dict(request.spec_kwargs)
        config_kwargs.update(options)
        config_kwargs.pop('target', None)
        config_kwargs.pop('backend', None)
        config_kwargs.pop('backend_name', None)

        task = options.get('task') if from_data is not None else config_kwargs.pop('task', None)
        data_type = options.get('data_type') if from_data is not None else config_kwargs.pop('data_type', None)
        if from_data is not None:
            config_kwargs.pop('task', None)
            config_kwargs.pop('data_type', None)

        return _create_data(
            features,
            target=target,
            backend=options.get('backend', None if is_predict else request.backend_name),
            task=task,
            data_type=data_type,
            from_data=from_data,
            **config_kwargs,
        )

    def fit(self,
            tensor_data: TensorData,
            predefined_model: Union[str, Pipeline] = None) -> Pipeline:

        MemoryAnalytics.start()

        plan = self._resolve_plan(tensor_data)
        self.train_preparation = TrainingPreparation.of(tensor_data)
        self.train_data, self._final_fit_data = self._plan_rows(tensor_data, plan)
        initial_timeout = self.params.timeout

        try:
            with use_plan(plan):
                return self._fit_with_plan(predefined_model)
        finally:
            self._final_fit_data = None
            self.params.timeout = initial_timeout
            MemoryAnalytics.finish()

    def _resolve_plan(self, tensor_data: TensorData) -> AutoMLPlan:
        """Fix the run plan of this fit and apply its Fedot parameters that were not passed explicitly."""
        plan = self.automl_plan
        self.data_profile = None
        if not isinstance(plan, AutoMLPlan):
            self.data_profile = profile_data(tensor_data, self.params.task.task_type)
            plan = plan(self.data_profile)
            self.log.info(f'Run plan from {plan.source}: {plan.to_dict()}')
        self.params.update({name: value for name, value in plan.fedot_params().items()
                            if name not in self._explicit_params})
        self.applied_plan = plan
        return plan

    def _plan_rows(self, tensor_data: TensorData, plan: AutoMLPlan) -> Tuple[TensorData, Optional[TensorData]]:
        """Rows for the search and, if the plan draws other ones, for the final fit."""
        sampling = plan.sampling
        if sampling is None:
            return tensor_data, None
        is_classification = self.params.task.task_type is TaskTypesEnum.classification
        search_data = sample_rows(tensor_data, sampling, sampling.rows, is_classification, self._plan_seed)
        if sampling.final_rows is None:
            return search_data, None
        return search_data, sample_rows(tensor_data, sampling, sampling.final_rows, is_classification,
                                        self._plan_seed)

    def _fit_with_plan(self, predefined_model: Union[str, Pipeline, None]) -> Pipeline:
        fit_context = self._prepare_fit_context()
        # TODO romankuklo: apply sampling stage and chunked ensemble
        # fit_context, train_data = self._apply_sampling_stage(fit_context, train_data)
        # self.train_data = train_data
        self._obtain_pipeline(
            fit_context=fit_context,
            predefined_model=predefined_model,
        )
        self._finalize_fit_model_if_required(
            fit_context=fit_context,
            predefined_model=predefined_model,
        )

        if isinstance(self.current_pipeline, Pipeline):
            self.log.message(f'Final pipeline: {graph_structure(self.current_pipeline)}')
        elif isinstance(self.current_pipeline, PipelineEnsemble):
            self.log.message(f'Final pipeline ensemble: {len(self.current_pipeline.pipelines)} pipelines')

        return self.current_pipeline

    def tune(self,
             tensor_data: Optional[TensorData] = None,
             metric_name: Optional[Union[str, MetricCallable]] = None,
             iterations: int = DEFAULT_TUNING_ITERATIONS_NUMBER,
             timeout: Optional[float] = None,
             cv_folds: Optional[int] = None,
             n_jobs: Optional[int] = None,
             show_progress: bool = False) -> Pipeline:
        """Method for hyperparameters tuning of current pipeline

        Args:
            tensor_data: data for tuning pipeline in one of the supported formats.
            metric_name: name of metric for quality tuning.
            iterations: numbers of tuning iterations.
            timeout: time for tuning (in minutes). If ``None`` or ``-1`` means tuning until max iteration reach.
            cv_folds: number of folds on data for cross-validation.
            n_jobs: num of ``n_jobs`` for parallelization (``-1`` for use all cpu's).
            show_progress: shows progress of tuning if ``True``.

        Returns:
            :class:`Pipeline` object.
        """
        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)
        if isinstance(self.current_pipeline, PipelineEnsemble):
            self.log.warning('Tuning for pipeline ensembles is not supported yet. Existing ensemble is returned.')
            return self.current_pipeline

        with fedot_composer_timer.launch_tuning('post'):
            tune_plan = build_tune_execution_plan(
                tensor_data=tensor_data,
                train_data=self.train_data,
                requested_cv_folds=cv_folds,
                default_cv_folds=self.params.get('cv_folds'),
                requested_n_jobs=n_jobs,
                default_n_jobs=self.params.n_jobs,
                requested_metric=metric_name,
                default_metric=self.metrics[0],
                seed=self.params.get('seed'),
            )

            pipeline_tuner = (TunerBuilder(self.params.task)
                              .with_tuner(SimultaneousTuner)
                              .with_cv_folds(tune_plan.cv_folds)
                              .with_random_seed(tune_plan.random_seed)
                              .with_evaluation_mode(self.params.get('evaluation_mode'))
                              .with_n_jobs(tune_plan.n_jobs)
                              .with_metric(tune_plan.metric)
                              .with_iterations(iterations)
                              .with_timeout(timeout)
                              .with_history(self.history)
                              .build(tune_plan.tensor_data))

            self.current_pipeline = pipeline_tuner.tune(self.current_pipeline, show_progress=show_progress)
            self.api_composer.was_tuned = pipeline_tuner.was_tuned

            # Tuner returns a not fitted pipeline, and it is required to fit on train dataset
            self.current_pipeline.fit(self.train_data)

        return self.current_pipeline

    def _prediction_data(self, features) -> TensorData:
        """Raw features are prepared with the training encodings; prepared data must come from them.

        A pipeline saved without :meth:`save` has no training preparation, so it accepts only prepared data,
        unchecked.
        """
        if isinstance(features, TensorData):
            if self.train_preparation is not None:
                check_prediction_data_preparation(self.train_preparation.trace_uuid, features.trace_uuid)
            return features
        if self.train_preparation is None:
            raise ValueError('Raw features need the training data preparation: fit the model in this session, '
                             'load one saved by Fedot.save, or pass data built with '
                             'create_data(features, from_data=train_data).')
        return self.create_data(features, from_data=self.train_preparation)

    def predict(
        self,
        tensor_data: Union[TensorData, FeaturesType],
        in_sample: bool = True,
        validation_blocks: Optional[int] = None,
        path_to_save: Optional[PathType] = None
    ) -> TensorData:
        """Runs prediction on a prepared :class:`TensorData` instance.

        Args:
            tensor_data: raw features (prepared like the training data), or test data from :meth:`create_data`
                with ``from_data=train``.
            in_sample: whether to use in-sample forecast for time series.
            validation_blocks: number of validation blocks for time series.
            path_to_save: if specified, path to save prediction to.

        Returns:
            :class:`TensorData` with prediction.
        """
        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)

        tensor_data = self._prediction_data(tensor_data)
        self.test_data = tensor_data
        with fedot_composer_timer.launch_predicting():
            self.prediction = self.data_processor.define_predictions(
                current_pipeline=self.current_pipeline,
                test_data=tensor_data,
                in_sample=in_sample,
                validation_blocks=validation_blocks,
            )

        if path_to_save is not None:
            self.save_predict(self.prediction, path_to_save)
        return self.prediction

    def predict_proba(self,
                      tensor_data: Union[TensorData, FeaturesType],
                      probs_for_all_classes: bool = False,
                      path_to_save: Optional[PathType] = None) -> torch.Tensor:
        """Predicts class probabilities using already fitted classification model

        Args:
            tensor_data: raw features, or test data from :meth:`create_data` with ``from_data=train``.
            probs_for_all_classes: if ``True`` - return probability for each class even for binary classification.
            path_to_save: if specified, path to save prediction to.

        Returns:
            A tensor with probabilities.
        """

        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)
        if self.params.task.task_type is not TaskTypesEnum.classification:
            raise ValueError('Probabilities of predictions are available only for classification')

        tensor_data = self._prediction_data(tensor_data)
        with fedot_composer_timer.launch_predicting():
            self.test_data = tensor_data
            predict_proba_plan = build_predict_proba_plan(probs_for_all_classes)
            self.prediction = self.current_pipeline.predict(tensor_data, output_mode=predict_proba_plan.output_mode)

        if path_to_save is not None:
            self.save_predict(self.prediction, path_to_save)
        return self.prediction.predict

    # TODO @romankuklo: refactor for TensorData
    def forecast(self,
                 tensor_data: TensorData,
                 horizon: Optional[int] = None,
                 path_to_save: Optional[PathType] = None) -> np.ndarray:
        self._check_forecast_applicable()

        forecast_plan = build_forecast_plan(
            requested_horizon=horizon,
            forecast_length=self.train_data.task.task_params.forecast_length,
        )
        self.test_data = self.data_processor.to_input_data(tensor_data)
        if forecast_plan.clear_target:
            self.test_data.target = None
        predict = out_of_sample_ts_forecast(
            self.current_pipeline, self.test_data, forecast_plan.horizon)
        self.prediction = convert_forecast_to_output(self.test_data, predict)
        self._is_in_sample_prediction = False
        if path_to_save is not None:
            self.save_predict(self.prediction, path_to_save)
        return self.prediction.predict

    def _check_forecast_applicable(self):
        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)

        if self.params.task.task_type != TaskTypesEnum.ts_forecasting:
            raise ValueError(
                'Forecasting can be used only for the time series')

    def explain(self, tensor_data: Optional[TensorData] = None,
                method: str = 'surrogate_dt', visualization: bool = True, **kwargs) -> Explainer:
        """Creates explanation for :attr:`~Fedot.current_pipeline` according to the selected ``method``.

        Args:
            tensor_data: samples to be explained. If ``None``, ``train_data`` from last fit will be used.
            method: explanation method, defaults to ``surrogate_dt``
            visualization: print and plot the explanation simultaneously, defaults to ``True``.
        Notes:
            An explanation can be retrieved later by executing :meth:`Explainer.visualize`.
        """
        explain_plan = build_explain_plan(method=method, visualization=visualization)
        return explain_pipeline(
            pipeline=self.current_pipeline,
            data=self.train_data if tensor_data is None else tensor_data,
            method=explain_plan.method,
            visualization=explain_plan.visualization,
            **kwargs,
        )

    def save(self, path: PathType):
        """Saves the fitted pipeline as ``Pipeline.save(path, create_subdir=False)`` does, and the training data
        preparation beside it (no training rows), so that the model restored by :meth:`load` predicts on raw features.

        Args:
            path: folder to save the model to, or path to its ``json`` file.
        """
        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)
        self.current_pipeline.save(path, create_subdir=False)
        with open(train_preparation_path(path), 'wb') as file:
            pickle.dump(self.train_preparation, file)

    def load(self, path: PathType):
        """Loads the model saved by :meth:`save`, or a pipeline saved by ``Pipeline.save``.

        A pipeline saved by ``Pipeline.save`` has no training data preparation, so it predicts only on prepared data.

        Args:
            path: folder with the model, or path to its ``json`` file.
        """
        self.current_pipeline = Pipeline()
        self.current_pipeline.load(path)
        preparation_path = train_preparation_path(path)
        self.train_preparation = None
        if preparation_path.exists():
            with open(preparation_path, 'rb') as file:
                self.train_preparation = pickle.load(file)

    def plot_pareto(self):
        metric_names = [str(metric) for metric in self.metrics]
        # archive_history stores archives of the best models.
        # Each archive is sorted from the best to the worst model,
        # so the best_candidates is sorted too.
        best_candidates = self.history.archive_history[-1]
        visualise_pareto(front=best_candidates,
                         objectives_names=metric_names,
                         show=True)

    def plot_prediction(self, in_sample: Optional[bool] = None, target: Optional[Any] = None):
        """Plots prediction obtained from a graph.

        Args:
            in_sample: if current prediction is in_sample (for time-series forecasting), plots predictions as future
                values.
            target: user-specified name of target variable for :class:`MultiModalData`.
        """
        task = self.params.task

        if self.prediction is not None:
            if task.task_type == TaskTypesEnum.ts_forecasting:
                in_sample = in_sample or self._is_in_sample_prediction
                plot_forecast(self.test_data, self.prediction,
                              in_sample, target)
            elif task.task_type == TaskTypesEnum.regression:
                plot_biplot(self.prediction)
            elif task.task_type == TaskTypesEnum.classification:
                self.predict_proba(self.test_data, probs_for_all_classes=True)
                plot_roc_auc(self.test_data, self.prediction)
            else:
                self.log.error('Not supported yet')
                raise NotImplementedError(
                    f"For task {task} plot prediction is not supported")
        else:
            self.log.error('No prediction to visualize')
            raise ValueError('Prediction from model is empty')

    def get_metrics(self,
                    tensor_data: TensorData,
                    metric_names: Union[str, List[str]] = None,
                    in_sample: Optional[bool] = None,
                    validation_blocks: Optional[int] = None,
                    rounding_order: int = 3) -> dict:
        """Gets quality metrics for a fitted graph

        Args:
            tensor_data: test data with ``target``; the fitted pipeline is evaluated on it.
            metric_names: names of required metrics.
            in_sample: used for time series forecasting.
                If True prediction will be obtained as ``.predict(..., in_sample=True)``.
            validation_blocks: number of validation blocks for time series in-sample forecast.
            rounding_order: number of decimal places for metrics

        Returns:
            Values of quality metrics.
        """
        metrics_plan = build_metrics_validation_plan(
            is_pipeline_fitted=self.current_pipeline is not None,
            metric_names=metric_names,
            default_metrics=self.metrics,
            requested_in_sample=in_sample,
            default_in_sample=self._is_in_sample_prediction,
            validation_blocks=validation_blocks,
            rounding_order=rounding_order,
        )

        self.test_data = tensor_data
        objective = MetricsObjective(metrics_plan.metrics)
        obj_eval = PipelineObjectiveEvaluateWithTensorData(objective=objective,
                                                           data_producer=lambda: (
                                                               yield self.train_data, tensor_data),
                                                           validation_blocks=metrics_plan.validation_blocks,
                                                           eval_n_jobs=self.params.n_jobs,
                                                           do_unfit=False)

        metrics = obj_eval.evaluate(self.current_pipeline).values
        metrics = {metric_name: round(-value if MetricsRepository.is_maximised(metric) else value,
                                      metrics_plan.rounding_order)
                   for metric_name, metric, value in zip(metrics_plan.metric_names, metrics_plan.metrics, metrics)}

        return metrics

    def save_predict(self, predicted_data: Union[TensorData, OutputData], path_to_save: PathType):
        """ Saves pipeline forecasts in csv file """
        saved_to_path = predicted_data.save_predict(path_to_save)
        self.log.message(f'Predictions saved to {saved_to_path}')

    def export_as_project(self, project_path='fedot_project.zip'):
        export_project_to_zip(zip_name=project_path, opt_history=self.history,
                              pipeline=self.current_pipeline,
                              train_data=self.train_data, test_data=self.test_data)

    def import_as_project(self, project_path='fedot_project.zip'):
        self.current_pipeline, self.train_data, self.test_data, self.history = \
            import_project_from_zip(zip_path=project_path)
        self.train_preparation = TrainingPreparation.of(self.train_data)
        self.predict(self.test_data)

    def return_report(self) -> pd.DataFrame:
        """ Function returns a report on time consumption.

            The following steps are presented in this report:
            - 'Data Definition (fit)': Time spent on data definition in fit().
            - 'Data Preprocessing': Total time spent on preprocessing data, includes fitting and predicting stages.
            - 'Fitting (summary)': Total time spent on Composing, Tuning and Training Inference.
            - 'Composing': Time spent on searching for the best pipeline.
            - 'Train Inference': Time spent on training the pipeline found during composing.
            - 'Tuning (composing)': Time spent on hyperparameters tuning in the whole fitting, if with_tune is True.
            - 'Tuning (after)': Time spent on .tune() (hyperparameters tuning) after composing.
            - 'Data Definition (predict)': Time spent on data definition in predict().
            - 'Predicting': Time spent on predicting (inference).
        """
        report = fedot_composer_timer.report

        if self.current_pipeline is None:
            raise ValueError(NOT_FITTED_ERR_MSG)

        report = pd.DataFrame(data=report.values(), index=report.keys())
        return report.iloc[:, 0].dt.components.iloc[:, :-2]

    @staticmethod
    def _init_logger(logging_level: int):
        # reset logging level for Singleton
        Log().reset_logging_level(logging_level)
        return default_log(prefix='FEDOT logger')
