from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Type, Union

from golem.core.optimisers.optimizer import GraphOptimizer

from fedot.api.automl_plan import AutoMLPlan, Planner
from fedot.api.builder_rules import build_fedot_kwargs, merge_builder_params
from fedot.api.main import Fedot
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.pipeline_composer_requirements_rules import PipelineEvaluationMode
from fedot.core.repository.metrics_repository import MetricIDType
from fedot.core.repository.tasks import TaskParams


class DefaultParamValue:
    def __repr__(self):
        return '<default value>'  # Visible in the documentation.


# Mock value used to filter out unset parameters.
DEFAULT_VALUE = DefaultParamValue()


class FedotBuilder:
    """ An alternative FEDOT API version with optional attributes being documented
    and separated into groups by meaning.
    Each of the groups has corresponding setter method, named starting with :obj:`setup_*`.
    Use these methods to set corresponding API attributes:

    * :meth:`~FedotBuilder.setup_composition` -> general AutoML parameters

    * :meth:`~FedotBuilder.setup_parallelization` -> parameters of computational parallelization by CPU jobs

    * :meth:`~FedotBuilder.setup_output` -> parameters of outputs: logging, cache directories, etc.

    * :meth:`~FedotBuilder.setup_evolution` -> parameters of ML pipelines evolutionary optimization

    * :meth:`~FedotBuilder.setup_pipeline_structure` -> constrains on ML pipeline structure

    * :meth:`~FedotBuilder.setup_pipeline_evaluation` -> parameters of ML pipelines quality evaluation

    * :meth:`~FedotBuilder.setup_data_preprocessing` -> parameters of input data preprocessing

    After all demanded attributes are set, use :meth:`~FedotBuilder.build` to get a parametrized instance of
    :class:`~fedot.api.main.Fedot`.

    Examples:
        Example 1:

        .. literalinclude:: ../../../examples/simple/api_builder/classification_with_api_builder.py

        Example 2:

        .. literalinclude:: ../../../examples/simple/api_builder/multiple_ts_forecasting_tasks.py

    Args:
        problem: name of a modelling problem to solve.

            .. details:: Possible options:

                - ``classification`` -> for classification task
                - ``regression`` -> for regression task
                - ``ts_forecasting`` -> for time series forecasting task
"""

    def __init__(self, problem: str):
        self.api_params: Dict[Any, Any] = dict(problem=problem)

    def __update_params(self, **new_params):
        """ Saves all parameters set by user to the dictionary ``self.api_params``. """

        self.api_params = merge_builder_params(
            self.api_params, new_params, DEFAULT_VALUE)

    def setup_composition(
            self,
            timeout: Optional[float] = DEFAULT_VALUE,
            task_params: TaskParams = DEFAULT_VALUE,
            seed: int = DEFAULT_VALUE,
            preset: str = DEFAULT_VALUE,
            with_tuning: bool = DEFAULT_VALUE,
            use_meta_rules: bool = DEFAULT_VALUE,
            automl_plan: Union[AutoMLPlan, Planner, None] = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets general AutoML parameters.

        Args:
            timeout: time for model design (in minutes): ``None`` or ``-1`` means infinite time.

            task_params: additional parameters of a task.

            seed: value for a fixed random seed.

            preset: name of the preset for model building (e.g. ``best_quality``, ``fast_train``, ``gpu``).
                Default value is ``auto``.

                .. details:: Possible options:

                    - ``best_quality`` -> All models that are available for this data type and task are used
                    - ``fast_train`` -> Models that learn quickly. This includes preprocessing operations
                      (data operations) that only reduce the dimensionality of the data, but cannot increase it.
                      For example, there are no polynomial features and one-hot encoding operations
                    - ``stable`` -> The most reliable preset in which the most stable operations are included
                    - ``auto`` -> Automatically determine which preset should be used
                    - ``gpu`` -> Models that use GPU resources for computation
                    - ``ts`` -> A special preset with models for time series forecasting task
                    - ``automl`` -> A special preset with only AutoML libraries such as TPOT and H2O as operations

            with_tuning: flag for tuning hyperparameters of the final evolved
                :class:`~fedot.core.pipelines.pipeline.Pipeline`. Defaults to ``True``.

            use_meta_rules: indicates whether to change set parameters according to FEDOT meta rules.

            automl_plan: experimental run plan or a planner that builds it from the profile of the training data,
                see :class:`~fedot.api.automl_plan.AutoMLPlan`. Defaults to the built-in rules.

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            timeout=timeout,
            task_params=task_params,
            seed=seed,
            preset=preset,
            with_tuning=with_tuning,
            use_meta_rules=use_meta_rules,
            automl_plan=automl_plan,
        )
        return self

    def setup_parallelization(
            self,
            n_jobs: int = DEFAULT_VALUE,
            parallelization_mode: str = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets parameters of computational parallelization by CPU jobs.

        Args:
            n_jobs: num of `jobs` for parallelization (set to ``-1`` to use all cpu's). Defaults to ``-1``.
            parallelization_mode: type of evaluation for groups of individuals (``populational`` or
                ``sequential``). Default value is ``populational``.
        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            n_jobs=n_jobs,
            parallelization_mode=parallelization_mode,
        )
        return self

    def setup_output(
            self,
            logging_level: int = DEFAULT_VALUE,
            show_progress: bool = DEFAULT_VALUE,
            keep_history: bool = DEFAULT_VALUE,
            history_dir: Optional[str] = DEFAULT_VALUE,
            cache_dir: Optional[str] = DEFAULT_VALUE,
            use_stats: Optional[bool] = DEFAULT_VALUE
    ) -> FedotBuilder:
        """ Sets parameters of outputs: logging, cache directories, etc.

        Args:
            logging_level: logging levels are the same as in
                `built-in logging library <https://docs.python.org/3/library/logging.html>`_.

                .. details:: Possible options:

                    - ``50`` -> critical
                    - ``40`` -> error
                    - ``30`` -> warning
                    - ``20`` -> info
                    - ``10`` -> debug
                    - ``0`` -> nonset

            show_progress: indicates whether to show progress using tqdm/tuner or not. Defaults to ``True``.

            keep_history: indicates if the framework should track evolutionary optimization history
                for possible further analysis. Defaults to ``True``.

            history_dir: relative or absolute path of a folder for composing history.
                By default, creates a folder named "FEDOT" in temporary system files of an OS.
                A relative path is relative to the default value.

            cache_dir: path to a directory containing cache files (if any cache is enabled).
                By default, creates a folder named "FEDOT" in temporary system files of an OS.

            use_stats: indicates whether to calculate and use cache usage statistics,
                such as the hit-to-total ratio. Defaults to ``False``

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            logging_level=logging_level,
            show_progress=show_progress,
            keep_history=keep_history,
            history_dir=history_dir,
            cache_dir=cache_dir,
            use_stats=use_stats
        )
        return self

    def setup_evolution(
            self,
            initial_assumption: Union[Pipeline,
                                      List[Pipeline]] = DEFAULT_VALUE,
            num_of_generations: Optional[int] = DEFAULT_VALUE,
            early_stopping_iterations: int = DEFAULT_VALUE,
            early_stopping_timeout: int = DEFAULT_VALUE,
            pop_size: int = DEFAULT_VALUE,
            keep_n_best: int = DEFAULT_VALUE,
            genetic_scheme: str = DEFAULT_VALUE,
            use_operations_cache: bool = DEFAULT_VALUE,
            use_predictions_cache: bool = DEFAULT_VALUE,
            optimizer: Optional[Type[GraphOptimizer]] = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets parameters of ML pipelines evolutionary optimization.

        Args:
            initial_assumption: initial assumption(s) for composer.
                Can be either a single :class:`Pipeline` or sequence of ones. Default values are task-specific and
                selected by the method
                :meth:`~fedot.api.api_utils.assumptions.task_assumptions.TaskAssumptions.for_task`.

            early_stopping_iterations: composer will stop after ``n`` generation without improving

            num_of_generations: number of evolutionary generations for composer. Defaults to ``None`` - no limit.

            early_stopping_iterations: composer will stop after ``n`` generation without improving.

            early_stopping_timeout: stagnation timeout in minutes: composer will stop after ``n`` minutes
                without improving. Defaults to ``10``.

            pop_size: size of population (generation) during composing. Defaults to ``20``.

            keep_n_best: number of the best individuals in generation that survive during the evolution.
                 Defaults to ``1``.

            genetic_scheme: name of the genetic scheme. Defaults to ``steady_state``.

            use_operations_cache: indicates whether to use pipeline structures caching. Defaults to ``True``.

            use_predictions_cache: indicates whether to use cache for fit/predict node's predictions. Defaults to ``True``.

            optimizer: inherit from :class:`golem.core.optimisers.optimizer.GraphOptimizer`
                to specify a custom optimizer.
                Default optimizer is :class:`golem.core.optimisers.genetic.gp_optimizer.EvoGraphOptimizer`.
                See the :doc:`example </advanced/external_optimizer>`.

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            initial_assumption=initial_assumption,
            num_of_generations=num_of_generations,
            early_stopping_iterations=early_stopping_iterations,
            early_stopping_timeout=early_stopping_timeout,
            pop_size=pop_size,
            keep_n_best=keep_n_best,
            genetic_scheme=genetic_scheme,
            use_operations_cache=use_operations_cache,
            use_predictions_cache=use_predictions_cache,
            optimizer=optimizer,
        )
        return self

    def setup_pipeline_structure(
            self,
            available_operations: List[str] = DEFAULT_VALUE,
            max_depth: int = DEFAULT_VALUE,
            max_arity: int = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets constrains on ML pipeline structure.

        Args:
            available_operations: list of model names to use. Pick the names according to operations repository.

                .. details:: All options:

                    - ``adareg`` -> AdaBoost Regressor
                    - ``ar`` -> AutoRegression
                    - ``arima`` -> ARIMA
                    - ``cgru`` -> Convolutional Gated Recurrent Unit
                    - ``bernb`` -> Naive Bayes Classifier (multivariate Bernoulli)
                    - ``catboost`` -> Catboost Classifier
                    - ``catboostreg`` -> Catboost Regressor
                    - ``dt`` -> Decision Tree Classifier
                    - ``dtreg`` -> Decision Tree Regressor
                    - ``gbr`` -> Gradient Boosting Regressor
                    - ``kmeans`` -> K-Means clustering
                    - ``knn`` -> K-nearest neighbors Classifier
                    - ``knnreg`` -> K-nearest neighbors Regressor
                    - ``lasso`` -> Lasso Linear Regressor
                    - ``lda`` -> Linear Discriminant Analysis
                    - ``lgbm`` -> Light Gradient Boosting Machine Classifier
                    - ``lgbmreg`` -> Light Gradient Boosting Machine Regressor
                    - ``linear`` -> Linear Regression Regressor
                    - ``logit`` -> Logistic Regression Classifier
                    - ``mlp`` -> Multi-layer Perceptron Classifier
                    - ``multinb`` -> Naive Bayes Classifier (multinomial)
                    - ``qda`` -> Quadratic Discriminant Analysis
                    - ``rf`` -> Random Forest Classifier
                    - ``rfr`` -> Random Forest Regressor
                    - ``ridge`` -> Ridge Linear Regressor
                    - ``polyfit`` -> Polynomial fitter
                    - ``sgdr`` -> Stochastic Gradient Descent Regressor
                    - ``stl_arima`` -> STL Decomposition with ARIMA
                    - ``glm`` -> Generalized Linear Models
                    - ``ets`` -> Exponential Smoothing
                    - ``locf`` -> Last Observation Carried Forward
                    - ``ts_naive_average`` -> Naive Average
                    - ``svc`` -> Support Vector Classifier
                    - ``svr`` -> Linear Support Vector Regressor
                    - ``treg`` -> Extra Trees Regressor
                    - ``xgboost`` -> Extreme Gradient Boosting Classifier
                    - ``xgboostreg`` -> Extreme Gradient Boosting Regressor
                    - ``cnn`` -> Convolutional Neural Network
                    - ``scaling`` -> Scaling
                    - ``normalization`` -> Normalization
                    - ``optional_preprocessing`` -> TensorData imputation and scaling
                    - ``pca`` -> Principal Component Analysis
                    - ``kernel_pca`` -> Kernel Principal Component Analysis
                    - ``fast_ica`` -> Independent Component Analysis
                    - ``poly_features`` -> Polynomial Features
                    - ``rfe_lin_reg`` -> Linear Regression Recursive Feature Elimination
                    - ``rfe_non_lin_reg`` -> Decision Tree Recursive Feature Elimination
                    - ``rfe_lin_class`` -> Logistic Regression Recursive Feature Elimination
                    - ``rfe_non_lin_class`` -> Decision Tree Recursive Feature Elimination
                    - ``isolation_forest_reg`` -> Regression Isolation Forest
                    - ``isolation_forest_class`` -> Classification Isolation Forest
                    - ``decompose`` -> Regression Decomposition
                    - ``class_decompose`` -> Classification Decomposition
                    - ``resample`` -> Resample features
                    - ``ransac_lin_reg`` -> Regression Random Sample Consensus
                    - ``ransac_non_lin_reg`` -> Decision Tree Random Sample Consensus
                    - ``cntvect`` -> Count Vectorizer
                    - ``text_clean`` -> Lemmatization and Stemming
                    - ``tfidf`` -> TF-IDF Vectorizer
                    - ``word2vec_pretrained`` -> Word2Vec
                    - ``lagged`` -> Lagged Transformation
                    - ``sparse_lagged`` -> Sparse Lagged Transformation
                    - ``smoothing`` -> Smoothing Transformation
                    - ``gaussian_filter`` -> Gaussian Filter Transformation
                    - ``diff_filter`` -> Derivative Filter Transformation
                    - ``cut`` -> Cut Transformation
                    - ``exog_ts`` -> Exogeneus Transformation
                    - ``topological_features`` -> Topological features

                .. details:: Tabular models available for composing:

                    - ``adareg`` -> AdaBoost Regressor
                    - ``catboost`` -> Catboost Classifier
                    - ``catboostreg`` -> Catboost Regressor
                    - ``knn`` -> K-nearest neighbors Classifier
                    - ``knnreg`` -> K-nearest neighbors Regressor
                    - ``lasso`` -> Lasso Linear Regressor
                    - ``lgbm`` -> Light Gradient Boosting Machine Classifier
                    - ``lgbmreg`` -> Light Gradient Boosting Machine Regressor
                    - ``linear`` -> Linear Regression Regressor
                    - ``logit`` -> Logistic Regression Classifier
                    - ``rf`` -> Random Forest Classifier
                    - ``rfr`` -> Random Forest Regressor
                    - ``ridge`` -> Ridge Linear Regressor
                    - ``treg`` -> Extra Trees Regressor
                    - ``xgboost`` -> Extreme Gradient Boosting Classifier
                    - ``xgboostreg`` -> Extreme Gradient Boosting Regressor

            max_depth: max depth of a pipeline. Defaults to ``6``.

            max_arity: max arity of a pipeline nodes. Defaults to ``3``.

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            available_operations=available_operations,
            max_depth=max_depth,
            max_arity=max_arity,
        )
        return self

    def setup_pipeline_evaluation(
            self,
            metric: Union[MetricIDType,
                          Sequence[MetricIDType]] = DEFAULT_VALUE,
            cv_folds: int = DEFAULT_VALUE,
            max_pipeline_fit_time: Optional[int] = DEFAULT_VALUE,
            collect_intermediate_metric: bool = DEFAULT_VALUE,
            *, evaluation_mode: Union[PipelineEvaluationMode, str] = DEFAULT_VALUE,
            gpu_jobs: int = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets parameters of ML pipelines quality evaluation.

        Args:
            metric:
                metric for quality calculation during composing, also is used for tuning if ``with_tuning=True``.

                .. details:: Default value depends on a given task:

                    - ``roc_auc_pen`` -> for classification
                    - ``rmse`` -> for regression & time series forecasting

                .. details:: Available metrics are listed in the following enumerations:

                    - classification -> \
                        :class:`~fedot.core.repository.metrics_repository.ClassificationMetricsEnum`
                    - regression -> \
                        :class:`~fedot.core.repository.metrics_repository.RegressionMetricsEnum`
                    - time series forcasting -> \
                        :class:`~fedot.core.repository.metrics_repository.TimeSeriesForecastingMetricsEnum`
                    - pipeline complexity (task-independent) -> \
                        :class:`~fedot.core.repository.metrics_repository.ComplexityMetricsEnum`

            gpu_jobs: concurrent CUDA workers for CPU-resident tabular CV search. Defaults to 0.

            evaluation_mode: pipeline evaluation mode: ``'default'`` for the standard data-split evaluation
                or ``'oof'`` for layer-wise out-of-fold evaluation. Defaults to ``'default'``.

            cv_folds: number of folds for cross-validation, or the number of folds per model in OOF mode.

                .. details:: Default value depends on a given ``problem``:

                    - ``5`` -> for classification and regression tasks
                    - ``3`` -> for time series forecasting task

            max_pipeline_fit_time: time constraint for operation fitting (in minutes).
                Once the limit is reached, a candidate pipeline will be dropped. Defaults to ``None`` - no limit.

            collect_intermediate_metric: save metrics for intermediate (non-root) nodes in composed
                :class:`Pipeline`.

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            metric=metric,
            evaluation_mode=evaluation_mode,
            gpu_jobs=gpu_jobs,
            cv_folds=cv_folds,
            max_pipeline_fit_time=max_pipeline_fit_time,
            collect_intermediate_metric=collect_intermediate_metric,
        )
        return self

    def setup_data_preprocessing(
            self,
            safe_mode: bool = DEFAULT_VALUE,
            use_preprocessing_cache: bool = DEFAULT_VALUE,
            use_optional_preprocessing: bool = DEFAULT_VALUE,
            sampling_config: Dict[str, Any] = DEFAULT_VALUE,
            chunked_ensemble_config: Dict[str, Any] = DEFAULT_VALUE,
            use_cache: bool = DEFAULT_VALUE,
            tensor_data_config: Dict[str, Any] = DEFAULT_VALUE,
    ) -> FedotBuilder:
        """ Sets parameters of input data preprocessing.

        Args:
            safe_mode: if set ``True`` it will cut large datasets to prevent memory overflow and use label encoder
                instead of one-hot encoder if summary cardinality of categorical features is high.
                Default value is ``False``.

            use_preprocessing_cache: bool indicating whether to use TensorData Cacher for
                obligatory preprocessing. Defaults to ``True``.

            use_optional_preprocessing: if ``True`` (default), initial assumptions include the
                ``optional_preprocessing`` pipeline node. Set ``False`` to skip it.

            sampling_config: optional configuration of pre-fit sampling stage.
                If ``None`` or unset, sampling stage is disabled.

            chunked_ensemble_config: optional configuration of chunked ensemble validation and aggregation.
                Used only when sampling stage runs in ``chunking`` mode.

            use_cache: whether FEDOT may use the disk cache.

            tensor_data_config: default data creation options for ``Fedot.create_data``.

        Returns:
            :class:`FedotBuilder` instance.
        """
        self.__update_params(
            safe_mode=safe_mode,
            use_preprocessing_cache=use_preprocessing_cache,
            use_optional_preprocessing=use_optional_preprocessing,
            sampling_config=sampling_config,
            chunked_ensemble_config=chunked_ensemble_config,
            use_cache=use_cache,
            tensor_data_config=tensor_data_config,
        )
        return self

    def build(self) -> Fedot:
        """ Initializes an instance of :class:`~fedot.api.main.Fedot` with accumulated parameters.

        Returns:
            :class:`~fedot.api.main.Fedot` instance.
        """
        return Fedot(**build_fedot_kwargs(self.api_params))
