from typing import Dict, Union

import torch
from golem.core.log import default_log

from fedot.api.api_utils.api_data_rules import plan_prediction
from fedot.core.data.input_data.data import InputData
from fedot.core.data.multimodal.multi_modal import MultiModalData
from fedot.core.pipelines.ensembling.pipeline_ensemble import PipelineEnsemble
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.ts_wrappers import in_sample_ts_forecast, convert_forecast_to_output
from fedot.core.repository.tasks import Task
from fedot.core.data.tensor_data import TensorData


class ApiDataProcessor:
    """
    Prediction post-processing for the API facade. Raw sources become TensorData through ``create_data``.
    """

    def __init__(self, task: Task):
        self.task = task
        self.log = default_log(self)

    def define_predictions(self,
                           current_pipeline: Union[Pipeline, PipelineEnsemble],
                           test_data: TensorData,
                           in_sample: bool = False,
                           validation_blocks: int = None) -> TensorData:
        """ Prepare predictions """
        forecast_length = getattr(
            self.task.task_params, 'forecast_length', None)
        prediction_plan = plan_prediction(
            task_type=self.task.task_type,
            in_sample=in_sample,
            validation_blocks=validation_blocks,
            forecast_length=forecast_length,
        )

        # TODO @lopa10ko: it should be refactored for TD
        # if prediction_plan.use_in_sample_forecast:
        #     forecast = in_sample_ts_forecast(
        #         current_pipeline, test_data, prediction_plan.horizon)
        #     idx = test_data.idx[-prediction_plan.horizon:]
        #     return convert_forecast_to_output(test_data, forecast, idx=idx)

        prediction = current_pipeline.predict(test_data)
        if prediction_plan.flatten_prediction:
            prediction.predict = torch.flatten(prediction.predict)
        return prediction

    def accept_and_apply_recommendations(self, input_data: Union[InputData, MultiModalData], recommendations: Dict):
        """Ignore InputAnalyser preprocessing recommendations and warn when any are given.

        ``ApiDataProcessor`` no longer owns a ``DataPreprocessor``/``DummyPreprocessor``,
        so actions like ``cut`` / ``label_encoded`` cannot be applied here. Callers still
        invoke this hook during fit; emit an explicit warning instead of a silent no-op.
        """
        if not recommendations:
            return

        keys = (
            sorted(recommendations.keys())
            if isinstance(recommendations, dict)
            else recommendations
        )
        self.log.warning(
            f'Ignoring preprocessing recommendations {keys}: ApiDataProcessor no longer '
            'owns a DataPreprocessor; InputAnalyser recommendations are not applied.'
        )
