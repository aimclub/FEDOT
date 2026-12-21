import platform
from typing import Any, Mapping, Optional
import warnings

from golem.utilities.requirements_notificator import warn_requirement
import torch

from fedot.core.backend.array_conversions import as_cupy, as_torch
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.model_target_rules import model_fit_target
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.schemas import validate_classification_output_mode
from fedot.core.operations.implementations.models.estimator_adapters import correct_n_neighbors
from fedot.core.operations.strategies.base import EvaluationStrategy
from fedot.utilities.random import ImplementationRandomStateHandler


try:
    import cupy
    import cuml
    from cuml.cluster import KMeans
    from cuml.ensemble import RandomForestClassifier, RandomForestRegressor
    from cuml.linear_model import (
        ElasticNet, Lasso, LinearRegression, LogisticRegression, MBSGDClassifier, MBSGDRegressor, Ridge,
    )
    from cuml.naive_bayes import BernoulliNB, MultinomialNB
    from cuml.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from cuml.solvers import CD
    from cuml.svm import SVC
except (ImportError, ModuleNotFoundError):
    warn_requirement('cupy / cuml', 'cuml-cu12')
    cupy = None
    cuml = None


class CuMLModelStrategy(EvaluationStrategy):
    """Common native cuML strategy for TensorData."""

    if cuml is not None:
        _operations_by_types = {
            'ridge': Ridge,
            'lasso': Lasso,
            'logit': LogisticRegression,
            'linear': LinearRegression,
            'rf': RandomForestClassifier,
            'rfr': RandomForestRegressor,
            'svc': SVC,
            'knn': KNeighborsClassifier,
            'knnreg': KNeighborsRegressor,
            'multinb': MultinomialNB,
            'bernb': BernoulliNB,
            'elasticnet': ElasticNet,
            'minibatchsgd': MBSGDClassifier,
            'mbsgdcregr': MBSGDRegressor,
            'cd': CD,
            'kmeans': KMeans,
        }
    else:
        _operations_by_types = {}

    def __init__(self, operation_type: str, params: Optional[OperationParameters] = None):
        if isinstance(params, dict):
            params = OperationParameters(**params)
        super().__init__(operation_type, params)
        _validate_cuml_environment()
        self.dtype = torch.float64 if operation_type == 'logit' else torch.float32
        self.operation_impl = self._convert_to_operation(operation_type)

    def fit(self, train_data: TensorData):
        """Fit a cuML estimator and keep TensorData transfers device-to-device."""
        features, device = self._features_to_cuml(train_data.features, self.dtype)
        parameters = adapt_cuml_parameters(self.operation_type, self.params_for_fit.to_dict())
        if self.operation_type in {'knn', 'knnreg'}:
            parameters['n_neighbors'] = correct_n_neighbors(parameters.get('n_neighbors', 5), len(train_data.features))
            self.params_for_fit.update(n_neighbors=parameters['n_neighbors'])
        operation_implementation = self.operation_impl(**parameters)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            with ImplementationRandomStateHandler(implementation=operation_implementation):
                if self.operation_type == 'kmeans':
                    operation_implementation.fit(features)
                else:
                    operation_implementation.fit(features, self._target_to_cuml(train_data, self.dtype, device))
        return operation_implementation

    def _features_to_cuml(self, features: torch.Tensor, dtype: torch.dtype):
        device = (self.execution.device if self.execution is not None else
                  features.device if features.is_cuda else torch.device('cuda'))
        features = as_torch(features, device=device, dtype=dtype, contiguous=True)
        return as_cupy(features), device

    @staticmethod
    def _target_to_cuml(train_data: TensorData, dtype: torch.dtype, device: torch.device):
        target = model_fit_target(train_data)
        if target.ndim != 1:
            raise ValueError('cuML model engines currently support a single target column')
        target = as_torch(target, device=device, dtype=dtype, contiguous=True)
        return as_cupy(target)

    def _convert_cuml_output(self, prediction, predict_data: TensorData) -> TensorData:
        runtime_prediction = as_torch(prediction, device=predict_data.device, contiguous=True)
        return self._replace_predict_in_tensor_data(runtime_prediction, predict_data)


def is_cuml_available() -> bool:
    """Whether the optional imports for the cuML strategy completed successfully."""
    return cuml is not None and cupy is not None


def _validate_cuml_environment():
    if not is_cuml_available():
        raise RuntimeError('cuML is not installed')
    release = platform.release().lower()
    if platform.system().lower() != 'linux' or 'microsoft' in release or 'wsl' in release:
        raise RuntimeError('cuML is enabled only on native Linux')
    if not torch.cuda.is_available():
        raise RuntimeError('cuML requires an available CUDA device')


def adapt_cuml_parameters(operation_type: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Translate shared FEDOT/sklearn parameters to the native cuML API."""
    adapted = dict(parameters)
    adapted.pop('n_jobs', None)
    if operation_type in {'rf', 'rfr'}:
        if 'criterion' in adapted:
            adapted['split_criterion'] = adapted.pop('criterion')
        adapted.setdefault('n_bins', 256)
    if operation_type == 'logit':
        adapted.setdefault('max_iter', 10000)
        adapted.setdefault('tol', 1e-7)
        adapted.setdefault('linesearch_max_iter', 200)
    if operation_type == 'svc':
        adapted['probability'] = True
    if operation_type in {'knn', 'knnreg'}:
        adapted.setdefault('metric', 'minkowski')
    if operation_type == 'kmeans':
        adapted.setdefault('n_clusters', 2)
    adapted['output_type'] = 'cupy'
    return adapted


class CuMLClassificationStrategy(CuMLModelStrategy):
    """Classification strategy for TensorData."""

    def fit(self, train_data: TensorData):
        operation_implementation = super().fit(train_data)
        # cuML is fitted on floating labels and its label dtype differs between estimators;
        # labels are returned in the training target dtype, as sklearn does.
        operation_implementation.fedot_label_dtype_ = train_data.target.dtype
        return operation_implementation

    @staticmethod
    def _labels(trained_operation, features) -> torch.Tensor:
        return as_torch(trained_operation.predict(features), dtype=trained_operation.fedot_label_dtype_)

    def predict(
        self,
        trained_operation,
        predict_data: TensorData,
    ) -> TensorData:
        features, _ = self._features_to_cuml(predict_data.features, self.dtype)
        if hasattr(trained_operation, 'predict_proba'):
            prediction = self._classification_output(
                lambda: self._labels(trained_operation, features),
                lambda: trained_operation.predict_proba(features),
                len(trained_operation.classes_))
        elif validate_classification_output_mode(self.output_mode) in ('labels', 'default', False):
            prediction = self._labels(trained_operation, features)
        else:
            raise ValueError(f'cuML {self.operation_type!r} does not provide class probabilities')
        return self._convert_cuml_output(prediction, predict_data)


class CuMLRegressionStrategy(CuMLModelStrategy):
    """Regression strategy for TensorData."""

    def predict(
        self,
        trained_operation,
        predict_data: TensorData,
    ) -> TensorData:
        features, _ = self._features_to_cuml(predict_data.features, self.dtype)
        prediction = trained_operation.predict(features)
        return self._convert_cuml_output(prediction, predict_data)


class CuMLClusteringStrategy(CuMLModelStrategy):
    """K-means strategy for TensorData."""

    def predict(
        self,
        trained_operation,
        predict_data: TensorData,
    ) -> TensorData:
        features, _ = self._features_to_cuml(predict_data.features, self.dtype)
        prediction = trained_operation.predict(features)
        return self._convert_cuml_output(prediction, predict_data)
