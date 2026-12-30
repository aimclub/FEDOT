from typing import Optional

import torch

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.strategies.base import EvaluationStrategy
from fedot.core.operations.implementations.models.boosting import (
    FedotCatBoostClassificationImplementation,
    FedotCatBoostRegressionImplementation,
    FedotXGBoostClassificationImplementation,
    FedotXGBoostRegressionImplementation,
    FedotLightGBMClassificationImplementation,
    FedotLightGBMRegressionImplementation,
)
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.utils import is_multi_output_target, is_multi_output_model
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.utilities.random import ImplementationRandomStateHandler


class BoostingStrategy(EvaluationStrategy):
    _operations_by_types = {
        'catboost': FedotCatBoostClassificationImplementation,
        'catboostreg': FedotCatBoostRegressionImplementation,
        'xgboost': FedotXGBoostClassificationImplementation,
        'xgboostreg': FedotXGBoostRegressionImplementation,
        'lgbm': FedotLightGBMClassificationImplementation,
        'lgbmreg': FedotLightGBMRegressionImplementation
    }

    def __init__(self, operation_type: str, params: Optional[OperationParameters] = None):
        self.operation_impl = self._convert_to_operation(operation_type)
        super().__init__(operation_type, params)

    def prepare_execution_params(self, params, device):
        return self.operation_impl.prepare_execution_params(params, device)

    def fit(self, train_data: TensorData):
        if train_data.task.task_type == TaskTypesEnum.ts_forecasting:
            raise ValueError(
                'Time series forecasting not supported for boosting models')

        params = self.params_for_fit.copy()
        multi_output = is_multi_output_target(train_data)
        if multi_output:
            if self.operation_type == 'catboost':
                params.update(loss_function='MultiLogloss')
            elif self.operation_type == 'catboostreg':
                params.update(loss_function='MultiRMSE')

        operation_implementation = self.operation_impl(params)
        operation_implementation.is_multi_target = multi_output

        with ImplementationRandomStateHandler(implementation=operation_implementation):
            operation_implementation.fit(train_data)

        return operation_implementation

    def predict(self, trained_operation, predict_data: TensorData) -> TensorData:
        raise NotImplementedError()


class BoostingClassificationStrategy(BoostingStrategy):
    def predict(self, trained_operation, predict_data: TensorData) -> TensorData:
        prediction = self._classification_output(
            lambda: trained_operation.predict(predict_data),
            lambda: self._probabilities(trained_operation, predict_data),
            len(trained_operation.classes_))
        return self._replace_predict_in_tensor_data(prediction, predict_data)

    @staticmethod
    def _probabilities(trained_operation, predict_data: TensorData) -> torch.Tensor:
        prediction = trained_operation.predict_proba(predict_data)
        if is_multi_output_model(trained_operation) and prediction.ndim == 2:
            # Native CatBoost/XGBoost return positive probabilities per target;
            # the LightGBM wrapper already has a class axis.
            prediction = torch.stack((1 - prediction, prediction), dim=-1)
        return prediction


class BoostingRegressionStrategy(BoostingStrategy):
    def predict(self, trained_operation, predict_data: TensorData) -> TensorData:
        prediction = trained_operation.predict(predict_data)
        return self._replace_predict_in_tensor_data(prediction, predict_data)
