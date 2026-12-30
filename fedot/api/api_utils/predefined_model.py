import traceback
from typing import Any, Union

from golem.core.log import LoggerAdapter

from fedot.api.api_utils.api_params_rules import resolve_operations_execution_scope
from fedot.api.api_utils.assumptions.assumptions_builder import AssumptionsBuilder
from fedot.api.api_utils.assumptions.preprocessing_builder import PreprocessingBuilder
from fedot.core.data.input_data.data import InputData
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.verification import verify_pipeline


class PredefinedModel:
    def __init__(
        self,
        predefined_model: Union[str, Pipeline],
        data: Any,
        log: LoggerAdapter,
        use_optional_preprocessing: bool = True,
        n_jobs: int = 1,
    ):
        self.predefined_model = predefined_model
        self.data = data
        self.log = log
        self.use_optional_preprocessing = use_optional_preprocessing
        self.n_jobs = n_jobs
        self.pipeline = self._get_pipeline()

    def _get_pipeline(self) -> Pipeline:
        missing_values = resolve_operations_execution_scope(self.data).missing_values
        if isinstance(self.predefined_model, Pipeline):
            pipelines = self.predefined_model
        elif self.predefined_model == 'auto':
            # Generate initial assumption automatically
            pipelines = AssumptionsBuilder.get(
                self.data,
                use_optional_preprocessing=self.use_optional_preprocessing,
            ).from_operations().build()[0]
        elif isinstance(self.predefined_model, str) and not missing_values:
            pipelines = Pipeline(PipelineNode(self.predefined_model))
        elif isinstance(self.predefined_model, str):
            # with missing values a bare model is rejected, so it gets the imputing preprocessing like assumptions
            pipelines = PreprocessingBuilder.builder(
                self.data.task.task_type, self.data, use_optional_preprocessing=self.use_optional_preprocessing,
            ).add_node(self.predefined_model).build()
        else:
            raise ValueError(
                f'{type(self.predefined_model)} is not supported as Fedot model')

        # TODO: Workaround for AtomizedModel
        if "atomized" in pipelines.descriptive_id:
            self.log.message(
                "Pipeline verification for AtomizedModel currently unavailable")
        else:
            verify_pipeline(
                pipelines, task_type=self.data.task.task_type, raise_on_failure=True,
                missing_values=missing_values)

        return pipelines

    def _fit_pipeline(self, method_name: str, failure_prefix: str):
        try:
            getattr(self.pipeline, method_name)(self.data, n_jobs=self.n_jobs)
        except Exception as ex:
            fit_failed_info = f'{failure_prefix} due to: {ex}.'
            advice_info = f'{fit_failed_info} Check pipeline structure and the correctness of the data'
            self.log.message(fit_failed_info)
            print(traceback.format_exc())
            raise ValueError(advice_info)
        return self.pipeline

    def fit(self):
        return self._fit_pipeline('fit', 'Predefined TensorData model fit was failed')
