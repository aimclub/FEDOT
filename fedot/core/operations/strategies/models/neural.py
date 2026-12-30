from typing import Optional

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.models.neural import (
    FTTransformerClassifier,
    FTTransformerRegressor,
    RealMLPClassifier,
    RealMLPRegressor,
    ResNetClassifier,
    ResNetRegressor,
    TabMClassifier,
    TabMRegressor,
    TorchLinearClassifier,
    TorchLinearRegressor,
    TorchMLPClassifier,
    TorchMLPRegressor,
)
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.operation_execution import prepare_device_params
from fedot.core.operations.strategies.base import EvaluationStrategy
from fedot.utilities.random import ImplementationRandomStateHandler


class NeuralTabularStrategy(EvaluationStrategy):
    """Shared TensorData contract for tabular neural model implementations."""

    _operations_by_types = {}

    def prepare_execution_params(self, params, device):
        return prepare_device_params(params, device)

    def __init__(self, operation_type: str, params: Optional[OperationParameters] = None):
        self.operation_impl = self._convert_to_operation(operation_type)
        super().__init__(operation_type, params)

    def fit(self, train_data: TensorData):
        operation_implementation = self.operation_impl(self.params_for_fit)
        with ImplementationRandomStateHandler(implementation=operation_implementation):
            operation_implementation.fit(train_data)
        return operation_implementation


class NeuralTabularClassificationStrategy(NeuralTabularStrategy):
    _operations_by_types = {
        'torch_linear': TorchLinearClassifier,
        'torch_mlp': TorchMLPClassifier,
        'tabm': TabMClassifier,
        'ft_transformer': FTTransformerClassifier,
        'tab_resnet': ResNetClassifier,
        'realmlp': RealMLPClassifier,
    }

    def predict(self, trained_operation, predict_data: TensorData) -> TensorData:
        prediction = self._classification_output(
            lambda: trained_operation.predict(predict_data).predict,
            lambda: trained_operation.predict_proba(predict_data).predict,
            len(trained_operation.classes_))
        return self._replace_predict_in_tensor_data(prediction, predict_data)


class NeuralTabularRegressionStrategy(NeuralTabularStrategy):
    _operations_by_types = {
        'torch_linear_reg': TorchLinearRegressor,
        'torch_mlp_reg': TorchMLPRegressor,
        'tabmreg': TabMRegressor,
        'ft_transformerreg': FTTransformerRegressor,
        'tab_resnetreg': ResNetRegressor,
        'realmlpreg': RealMLPRegressor,
    }

    def predict(self, trained_operation, predict_data: TensorData) -> TensorData:
        return trained_operation.predict(predict_data)
