from __future__ import annotations

from abc import abstractmethod
import copy
from dataclasses import replace
import functools
import random
from typing import Any, Callable, Optional, Sequence

from golem.utilities.utilities import determine_n_jobs
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, QuantileTransformer
import torch
from torch import nn
from torch.nn import functional as F

from fedot.core.backend.array_conversions import as_numpy, as_torch
from fedot.core.data.split.validation_split import train_validation_indices
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.base import ModelImplementation
from fedot.core.operations.model_target_rules import model_fit_target
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.tasks import TaskTypesEnum


def _predict_in_batches(predict_batch: Callable[..., torch.Tensor], batch_size: int,
                        *features: torch.Tensor, labels: bool = False) -> torch.Tensor:
    """Write batches directly to the result, reducing class probabilities to indices when requested."""
    n_rows = len(features[0])
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')

    def predict(rows: slice):
        batch = predict_batch(*(x[rows] for x in features))
        return batch.argmax(dim=-1) if labels else batch

    first = predict(slice(0, batch_size))
    if n_rows <= batch_size:
        return first
    output = first.new_empty((n_rows, *first.shape[1:]))
    output[:batch_size] = first
    for start in range(batch_size, n_rows, batch_size):
        rows = slice(start, start + batch_size)
        output[rows] = predict(rows)
    return output


class TorchTabularModel(ModelImplementation):
    """Native Torch model contract for preprocessed tabular ``TensorData``.

    Required runtime fields are ``features`` (2D floating tensor), ``target`` for
    fit, ``task`` and ``dataloader_kwargs``. The fitted feature count and scaling
    statistics are retained so prediction follows exactly the fit-time contract.
    """

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.module: Optional[nn.Module] = None
        self.device = torch.device('cpu')
        self.n_features_in_: Optional[int] = None
        self.feature_mean_: Optional[torch.Tensor] = None
        self.feature_scale_: Optional[torch.Tensor] = None
        self.target_mean_: Optional[torch.Tensor] = None
        self.target_scale_: Optional[torch.Tensor] = None
        self.random_state = int(self.params.get('random_state', 42))

    def fit(self, input_data: TensorData) -> 'TorchTabularModel':
        features, target = self._fit_tensors(input_data)
        self._configure_training(input_data)
        torch.manual_seed(self.random_state)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.random_state)

        features = features.to(self.device, dtype=torch.float32)
        target = target.to(self.device)
        train_idx, validation_idx = self._train_validation_indices(
            target, stratify=input_data.task.task_type is TaskTypesEnum.classification,
            row_origin_idx=input_data.row_origin_idx)
        self._fit_scaler(features[train_idx])
        features = self._scale(features)
        target = self._prepare_target(target, train_idx)

        self.n_features_in_ = features.shape[1]
        self.module = self._build_module(
            self.n_features_in_, self._output_width()).to(self.device)
        self._fit_module(features, target, train_idx, validation_idx)
        self.module.eval()
        return self

    def predict(self, input_data: TensorData) -> TensorData:
        return replace(input_data, predict=self._prediction(input_data))

    def _configure_training(self, input_data: TensorData):
        params = self.params.to_dict()
        requested_batch_size = params.get('batch_size', input_data.dataloader_kwargs.get('batch_size', 32))
        self.batch_size = min(len(input_data.features), int(requested_batch_size))
        if self.batch_size <= 0:
            raise ValueError('batch_size must be positive')
        self.device = torch.device(resolve_torch_device(
            requested_device=str(params.get('device', 'auto')),
            input_device=str(input_data.device),
            cuda_available=torch.cuda.is_available(),
        ))
        self.random_state = int(params.get('random_state', 42))
        self._configure_optimization(params)

    def _configure_optimization(self, params: dict):
        """Read the iterative-training parameters; closed-form models override this."""
        self.validation_fraction = float(params.get('validation_fraction', 0.1))
        self.epochs = int(params.get('epochs', 200))
        self.patience = int(params.get('patience', 20))
        self.learning_rate = float(params.get('learning_rate', 0.01))
        if self.epochs <= 0:
            raise ValueError('epochs must be positive')
        if self.patience <= 0:
            raise ValueError('patience must be positive')
        if self.learning_rate <= 0:
            raise ValueError('learning_rate must be positive')
        self.hidden_layer_sizes = normalize_hidden_layer_sizes(params.get('hidden_layer_sizes'))
        self.weight_decay = float(params.get('weight_decay', 0.0001))

    def _fit_tensors(self, input_data: TensorData) -> tuple[torch.Tensor, torch.Tensor]:
        if input_data.target is None:
            raise ValueError(
                'TensorData.target is required to fit a Torch model')
        features = input_data.features
        if features.ndim != 2:
            raise ValueError(
                f'Torch tabular models require 2D features, got shape {tuple(features.shape)}')
        target = model_fit_target(input_data)
        if target.ndim != 1:
            raise ValueError(
                'Torch tabular models currently support a single target column')
        return features, target

    def _train_validation_indices(self, target: torch.Tensor, *,
                                  stratify: bool = False, row_origin_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
        return train_validation_indices(target, self.validation_fraction,
                                        stratify=stratify, random_seed=self.random_state,
                                        row_origin_idx=row_origin_idx)

    def _fit_scaler(self, features: torch.Tensor):
        self.feature_mean_ = features.mean(dim=0)
        scale = features.std(dim=0, correction=0)
        self.feature_scale_ = torch.where(scale > torch.finfo(
            features.dtype).eps, scale, torch.ones_like(scale))

    def _scale(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.feature_mean_) / self.feature_scale_

    def _build_module(self, n_features: int, output_width: int) -> nn.Module:
        widths = (n_features, *self.hidden_layer_sizes, output_width)
        layers = []
        for layer_idx, (input_width, next_width) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(input_width, next_width))
            if layer_idx < len(widths) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def _fit_module(
        self,
        features: torch.Tensor,
        target: torch.Tensor,
        train_idx: torch.Tensor,
        validation_idx: torch.Tensor,
    ):
        optimizer = torch.optim.AdamW(
            self.module.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        best_loss = float('inf')
        best_state = copy.deepcopy(self.module.state_dict())
        patience_left = self.patience
        generator = torch.Generator(device=self.device).manual_seed(
            self.random_state)

        for _ in range(self.epochs):
            self.module.train()
            permutation = train_idx[torch.randperm(
                len(train_idx), generator=generator, device=self.device)]
            for batch_idx in permutation.split(self.batch_size):
                optimizer.zero_grad()
                loss = self._loss(self.module(
                    features[batch_idx]), target[batch_idx])
                loss.backward()
                optimizer.step()

            if len(validation_idx) == 0:
                continue
            validation_loss = self._validation_loss(
                features[validation_idx], target[validation_idx])
            if validation_loss < best_loss:
                best_loss = validation_loss
                patience_left = self.patience
                best_state = copy.deepcopy(self.module.state_dict())
            else:
                patience_left -= 1
                if patience_left == 0:
                    break

        if len(validation_idx) > 0:
            self.module.load_state_dict(best_state)

    @torch.inference_mode()
    def _validation_loss(self, features: torch.Tensor, target: torch.Tensor) -> float:
        self.module.eval()
        return float(self._loss(self.module(features), target).detach().cpu())

    @torch.inference_mode()
    def _prediction(self, input_data: TensorData, *, labels: bool = False) -> torch.Tensor:
        if self.module is None:
            raise ValueError(f'{self.__class__.__name__} is not fitted yet')
        features = input_data.features
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError(
                f'Expected 2D features with {self.n_features_in_} columns, got {tuple(features.shape)}')
        source_device = features.device
        features = self._scale(features.to(self.device, dtype=torch.float32))
        self.module.eval()
        return _predict_in_batches(self._predict_batch, self.batch_size, features, labels=labels).to(source_device)

    def _predict_batch(self, features: torch.Tensor) -> torch.Tensor:
        return self._postprocess_prediction(self.module(features))

    @abstractmethod
    def _prepare_target(self, target: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def _output_width(self) -> int:
        pass

    @abstractmethod
    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def _postprocess_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        pass


class TorchClassificationModel(TorchTabularModel):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.classes_: Optional[torch.Tensor] = None

    def _prepare_target(self, target: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
        self.classes_, encoded = torch.unique(
            target, sorted=True, return_inverse=True)
        return encoded.long()

    def _output_width(self) -> int:
        return len(self.classes_)

    @staticmethod
    def _loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(prediction, target)

    @staticmethod
    def _postprocess_prediction(prediction: torch.Tensor) -> torch.Tensor:
        return torch.softmax(prediction, dim=-1)

    def predict_proba(self, input_data: TensorData) -> TensorData:
        return replace(input_data, predict=self._prediction(input_data))

    def predict(self, input_data: TensorData) -> TensorData:
        indices = self._prediction(input_data, labels=True)
        return replace(input_data, predict=self.classes_.to(indices.device)[indices])


class TorchRegressionModel(TorchTabularModel):
    def _prepare_target(self, target: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
        target = target.to(dtype=torch.float32)
        self.target_mean_ = target[train_idx].mean()
        scale = target[train_idx].std(correction=0)
        self.target_scale_ = torch.where(
            scale > torch.finfo(target.dtype).eps,
            scale,
            torch.ones_like(scale),
        )
        return (target - self.target_mean_) / self.target_scale_

    @staticmethod
    def _output_width() -> int:
        return 1

    @staticmethod
    def _loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(prediction[:, 0], target)

    def _postprocess_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction[:, 0] * self.target_scale_ + self.target_mean_


class TorchLinearClassifier(TorchClassificationModel):
    """Multinomial linear classifier trained natively on Torch tensors."""

    def _build_module(self, n_features: int, output_width: int) -> nn.Module:
        return nn.Linear(n_features, output_width)


class TorchMLPClassifier(TorchClassificationModel):
    """Feed-forward classifier trained natively on Torch tensors."""


class TorchLinearRegressor(TorchRegressionModel):
    """Ordinary least-squares regressor solved in closed form on Torch tensors.

    The minimum-norm solution is computed through the pseudo-inverse on every device, so
    constant or collinear columns (e.g. a one-hot level absent from a fold) receive zero or
    shared weights. ``torch.linalg.lstsq`` is not used: on CUDA it supports only the
    full-rank ``gels`` driver and silently returns NaN for rank-deficient designs.
    All rows are used for the fit; no iterative-training parameters apply.
    """

    def _configure_optimization(self, params: dict):
        self.validation_fraction = 0.0

    def _build_module(self, n_features: int, output_width: int) -> nn.Module:
        return nn.Linear(n_features, output_width)

    def _fit_module(
        self,
        features: torch.Tensor,
        target: torch.Tensor,
        train_idx: torch.Tensor,
        validation_idx: torch.Tensor,
    ):
        train_features = features[train_idx]
        design = torch.cat(
            [train_features, torch.ones(
                (len(train_features), 1), device=self.device)],
            dim=1,
        )
        coefficients = torch.linalg.pinv(design) @ target[train_idx]
        with torch.no_grad():
            self.module.weight.copy_(coefficients[:-1][None, :])
            self.module.bias.copy_(coefficients[-1:])


class TorchMLPRegressor(TorchRegressionModel):
    """Feed-forward regressor trained natively on Torch tensors."""


def resolve_torch_device(requested_device: str, input_device: str, cuda_available: bool) -> str:
    """Resolve model device while preserving the TensorData runtime by default."""
    if requested_device == 'auto':
        return input_device
    if requested_device.startswith('cuda') and not cuda_available:
        raise ValueError("device='cuda' was requested, but CUDA is unavailable")
    if requested_device == 'cuda' and input_device.startswith('cuda:'):
        return input_device
    if requested_device != 'cpu' and requested_device != 'cuda' and not requested_device.startswith('cuda:'):
        raise ValueError(f'Unsupported Torch device: {requested_device!r}')
    return requested_device


def normalize_hidden_layer_sizes(value: Any) -> tuple[int, ...]:
    """Normalize sklearn-compatible hidden-layer notation."""
    if value is None:
        return ()
    if isinstance(value, int):
        sizes = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sizes = tuple(int(size) for size in value)
    else:
        raise ValueError('hidden_layer_sizes must be an int or a sequence of ints')
    if any(size <= 0 for size in sizes):
        raise ValueError('hidden_layer_sizes values must be positive')
    return sizes


def scoped_torch_threads(method):
    """Run a model method with ``n_jobs`` intra-op Torch threads and restore the process setting after it."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        previous = torch.get_num_threads()
        torch.set_num_threads(determine_n_jobs(self.params.get('n_jobs', 1)))
        try:
            return method(self, *args, **kwargs)
        finally:
            torch.set_num_threads(previous)

    return wrapper


class NeuralTabularModelImplementation(ModelImplementation):
    """Base implementation for experimental TensorData-only tabular models."""

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = None
        self.classes_ = None
        self.cat_col_names = []
        self.feature_names = None

    @scoped_torch_threads
    def fit(self, input_data: TensorData):
        if len(input_data.features) < 2:
            raise ValueError('At least two samples are required to fit a neural tabular model.')
        self._setup_random_state(input_data)
        original = input_data.get_not_encoded_data()
        target = self._encode_target(model_fit_target(input_data))
        train, validation = train_validation_indices(
            target, self.params.get('val_fraction', 0.2), stratify=self._is_classification,
            random_seed=self.params.get('random_state', 42), row_origin_idx=input_data.row_origin_idx)
        # Original categories are a host array; only the row positions cross the device boundary.
        train_rows, validation_rows = train.cpu().numpy(), validation.cpu().numpy()
        train_numerical = as_numpy(original.numerical_features[train])
        train_categorical = original.categorical_features[train_rows]
        self.preprocessor = TabMPreprocessor(
            random_state=self.params.get('random_state', 42),
            num_emb_n_bins=self.params.get('num_emb_n_bins', self._default_num_emb_n_bins()),
        ).fit(train_numerical, train_categorical)
        x_num, x_cat = self.preprocessor.transform(train_numerical, train_categorical)
        train_tensors = self._to_torch_tensors(x_num, x_cat, target[train], fit_regression_target=True)
        val_tensors = None
        if len(validation):
            val_num, val_cat = self.preprocessor.transform(
                as_numpy(original.numerical_features[validation]),
                original.categorical_features[validation_rows])
            val_tensors = self._to_torch_tensors(val_num, val_cat, target[validation])
        self.model = self._make_model(x_num.shape[1]).to(self.device_)
        self._fit_model(train_tensors, val_tensors)
        self.model.eval()
        return self

    def _setup_random_state(self, input_data: TensorData):
        seed = self.params.get('random_state', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.device_ = torch.device(self._device(input_data))

    def _batch_size(self, n_train: int) -> int:
        batch_size = self.params.get('batch_size', 'auto')
        if batch_size == 'auto':
            return min(256, n_train)
        return min(int(batch_size), n_train)

    def _output_dim(self) -> int:
        if self._is_classification:
            return len(self.classes_)
        return 1

    def _to_torch_tensors(self, x_num: np.ndarray, x_cat: np.ndarray, y: torch.Tensor,
                          fit_regression_target: bool = False) -> dict[str, torch.Tensor]:
        target = as_torch(y, dtype=torch.long if self._is_classification else torch.float32, device=self.device_)
        if not self._is_classification:
            if fit_regression_target:
                self.y_mean_ = target.mean()
                self.y_std_ = target.std(correction=0)
            target = (target - self.y_mean_) / (self.y_std_ + 1e-30)
        return {
            'x_num': as_torch(x_num, dtype=torch.float32, device=self.device_),
            'x_cat': as_torch(x_cat, dtype=torch.long, device=self.device_),
            'y': target,
        }

    def _make_optimizer(self):
        return torch.optim.AdamW(
            self.model.parameters(), lr=self.params.get('lr', 0.001),
            weight_decay=self.params.get('weight_decay', 0.0001))

    def _fit_model(self, train_tensors: dict[str, torch.Tensor], val_tensors: Optional[dict[str, torch.Tensor]]):
        optimizer = self._make_optimizer()
        n_train = len(train_tensors['y'])
        batch_size = self._batch_size(n_train)
        best_loss = float('inf')
        best_state = copy.deepcopy(self.model.state_dict()) if val_tensors is not None else None
        remaining_patience = self.params.get('patience', 6)

        for _ in range(self.params.get('n_epochs', 30)):
            self.model.train()
            for batch_idx in self._batch_indices(n_train, batch_size):
                optimizer.zero_grad()
                prediction = self._forward(
                    train_tensors['x_num'][batch_idx], train_tensors['x_cat'][batch_idx])
                loss = self._loss(prediction, train_tensors['y'][batch_idx])
                loss.backward()
                gradient_norm = self.params.get('gradient_clipping_norm', 1.0)
                if gradient_norm is not None and gradient_norm != 'none':
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), gradient_norm)
                optimizer.step()

            if val_tensors is None:
                continue
            val_loss = self._validation_loss(val_tensors)
            if val_loss < best_loss:
                best_loss = val_loss
                remaining_patience = self.params.get('patience', 6)
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                remaining_patience -= 1
                if remaining_patience == 0:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def _batch_indices(self, n_train: int, batch_size: int):
        return torch.randperm(n_train, device=self.device_).split(batch_size)

    def _forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        return self.model(x_num, x_cat)

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self._is_classification:
            return F.cross_entropy(prediction, target)
        return F.mse_loss(prediction.squeeze(-1), target)

    @torch.inference_mode()
    def _validation_loss(self, tensors: dict[str, torch.Tensor]) -> float:
        self.model.eval()
        batch_size = self.params.get(
            'eval_batch_size', self._batch_size(len(tensors['y'])))
        total_loss = 0.0
        total_size = 0
        for batch_idx in torch.arange(len(tensors['y']), device=self.device_).split(batch_size):
            prediction = self._forward(
                tensors['x_num'][batch_idx], tensors['x_cat'][batch_idx])
            loss = self._loss(prediction, tensors['y'][batch_idx])
            n_batch = len(batch_idx)
            total_loss += float(loss.detach().cpu()) * n_batch
            total_size += n_batch
        return total_loss / total_size

    @torch.inference_mode()
    @scoped_torch_threads
    def _predict_raw(self, input_data: TensorData, *, labels: bool = False) -> torch.Tensor:
        original = input_data.get_not_encoded_data()
        x_num, x_cat = self.preprocessor.transform(as_numpy(original.numerical_features),
                                                   original.categorical_features)
        x_num = as_torch(
            x_num, dtype=torch.float32, device=self.device_)
        x_cat = as_torch(x_cat, dtype=torch.long, device=self.device_)

        self.model.eval()
        eval_batch_size = self.params.get('eval_batch_size', 1024)
        return _predict_in_batches(self._predict_batch, eval_batch_size, x_num, x_cat, labels=labels)

    def _predict_batch(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        prediction = self._forward(x_num, x_cat)
        if self._is_classification:
            return self._aggregate_prediction(F.softmax(prediction, dim=-1))
        return self._aggregate_prediction(prediction.squeeze(-1)) * self.y_std_ + self.y_mean_

    def _aggregate_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction

    def predict(self, input_data: TensorData):
        prediction = self._predict_raw(input_data, labels=self._is_classification)
        if self._is_classification:
            prediction = self._decode_prediction(prediction)
        return self._output(input_data, prediction)

    def predict_proba(self, input_data: TensorData):
        prediction = self._predict_raw(input_data)
        return self._output(input_data, prediction)

    def _to_frame(self, tensor_data: TensorData) -> pd.DataFrame:
        """Numerical block plus one pandas ``category`` column per original categorical source.

        With ``enable_categorical=False`` the encoded ``features`` are used and no column is categorical.
        """
        if not self.params.get('enable_categorical', True):
            features = as_numpy(tensor_data.features)
            self.feature_names = [f'f_{i}' for i in range(features.shape[1])]
            self.cat_col_names = []
            return pd.DataFrame(features, columns=self.feature_names)
        original = tensor_data.get_not_encoded_data()
        numerical = as_numpy(original.numerical_features)
        n_numerical = numerical.shape[1]
        n_columns = n_numerical + original.categorical_features.shape[1]
        feature_names = original.features_names
        if feature_names is None or len(set(map(str, feature_names))) != n_columns:
            feature_names = [f'f_{i}' for i in range(n_columns)]
        feature_names = [str(name) for name in feature_names]
        self.feature_names = feature_names

        frame = pd.DataFrame(numerical, columns=feature_names[:n_numerical])
        self.cat_col_names = feature_names[n_numerical:]
        for position, col in enumerate(self.cat_col_names):
            frame[col] = pd.Series(original.categorical_features[:, position]).astype('category')
        return frame

    def _device(self, tensor_data: TensorData) -> str:
        device = self.params.get('device', 'auto')
        if device != 'auto':
            return device
        if tensor_data.device.type == 'cuda':
            return str(tensor_data.device)
        return 'cpu'

    def _output(self, tensor_data: TensorData, prediction: np.ndarray | torch.Tensor) -> TensorData:
        prediction = as_torch(
            prediction,
            device=tensor_data.features.device,
        )
        return replace(tensor_data, predict=prediction)

    def _encode_target(self, y):
        if self._is_classification:
            if isinstance(y, torch.Tensor):
                self.classes_, encoded = torch.unique(y, return_inverse=True)
                return encoded
            self.classes_, encoded = np.unique(y, return_inverse=True)
            return encoded.astype(np.int64)
        return y.float() if isinstance(y, torch.Tensor) else y.astype(np.float32)

    @property
    def _is_classification(self) -> bool:
        return False

    def _decode_prediction(self, prediction):
        if self._is_classification and self.classes_ is not None:
            if isinstance(prediction, torch.Tensor):
                classes = as_torch(self.classes_, device=prediction.device)
                return classes[prediction.long()]
            return self.classes_[np.asarray(prediction, dtype=int)]
        return prediction


class NeuralTabularClassificationImplementation(NeuralTabularModelImplementation):
    @property
    def _is_classification(self) -> bool:
        return True


class TabMCategoryEncoder:
    def __init__(self):
        self.mappings = []
        self.cardinalities = []

    def fit(self, values: np.ndarray):
        # Values are compared as text: constant imputation can mix a numeric fill value into string categories.
        self.mappings = []
        self.cardinalities = []
        for col_idx in range(values.shape[1]):
            col = values[:, col_idx]
            categories = sorted(set(map(str, col[~pd.isna(col)])))
            mapping = {category: idx for idx, category in enumerate(categories)}
            self.mappings.append(mapping)
            self.cardinalities.append(len(mapping))
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        encoded = np.empty(values.shape, dtype=np.int64)
        for col_idx, mapping in enumerate(self.mappings):
            unknown_idx = len(mapping)
            encoded[:, col_idx] = [
                mapping.get(str(value), unknown_idx) if not pd.isna(
                    value) else unknown_idx
                for value in values[:, col_idx]
            ]
        return encoded


class TabMPreprocessor:
    """Prepare the numerical block and the original categories of ``TensorData.get_not_encoded_data()``."""

    def __init__(self, random_state: int, num_emb_n_bins: int):
        self.cat_encoder = TabMCategoryEncoder()
        self.num_imputer = None
        self.num_quantile_transformer = None
        self.num_bins_encoder = None
        self.num_col_mask = None
        self.random_state = random_state
        self.num_emb_n_bins = num_emb_n_bins

    def fit(self, numerical: np.ndarray, categorical: np.ndarray):
        self.cat_encoder.fit(categorical)
        if numerical.shape[1] > 0:
            numerical = numerical.astype(np.float32)
            n_quantiles = min(max(len(numerical) // 2, 10),
                              1000, len(numerical))
            self.num_imputer = SimpleImputer(add_indicator=True)
            self.num_quantile_transformer = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution='normal',
                random_state=self.random_state,
            )
            numerical = self.num_imputer.fit_transform(numerical)
            quantile_features = self.num_quantile_transformer.fit_transform(
                numerical)
            if self.num_emb_n_bins > 1:
                self.num_bins_encoder = KBinsDiscretizer(
                    n_bins=min(self.num_emb_n_bins, max(
                        2, len(numerical) // 2)),
                    encode='onehot-dense',
                    strategy='quantile',
                    random_state=self.random_state,
                )
                binned_features = self.num_bins_encoder.fit_transform(
                    numerical)
                numerical = np.hstack([quantile_features, binned_features])
            else:
                numerical = quantile_features
            self.num_col_mask = np.nanstd(numerical, axis=0) > 1e-12
        else:
            self.num_col_mask = np.array([], dtype=bool)
        return self

    def transform(self, numerical: np.ndarray, categorical: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.num_imputer is not None:
            numerical = self.num_imputer.transform(numerical.astype(np.float32))
            quantile_features = self.num_quantile_transformer.transform(
                numerical)
            if self.num_bins_encoder is not None:
                binned_features = self.num_bins_encoder.transform(numerical)
                numerical = np.hstack([quantile_features, binned_features])
            else:
                numerical = quantile_features
            numerical = numerical[:, self.num_col_mask].astype(np.float32)
        else:
            numerical = np.empty((len(numerical), 0), dtype=np.float32)
        return numerical, self.cat_encoder.transform(categorical)


class TabMNetwork(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        output_dim: int,
        d_block: int,
        dropout: float,
        tabm_k: int,
        n_blocks: int,
        arch_type: str,
        share_training_batches: bool,
    ):
        super().__init__()
        import tabm as tabm_lib

        self.k = tabm_k
        self.share_training_batches = share_training_batches
        self.model = tabm_lib.TabM.make(
            n_num_features=n_num_features,
            cat_cardinalities=[cardinality +
                               1 for cardinality in cat_cardinalities] or None,
            d_out=output_dim,
            d_block=d_block,
            dropout=dropout,
            k=tabm_k,
            n_blocks=n_blocks,
            arch_type=arch_type,
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if self.training and not self.share_training_batches:
            x_num = x_num.reshape(len(x_num) // self.k,
                                  self.k, *x_num.shape[1:])
            x_cat = x_cat.reshape(len(x_cat) // self.k,
                                  self.k, *x_cat.shape[1:])
        x_num = x_num if x_num.shape[-1] > 0 else None
        x_cat = x_cat if x_cat.shape[-1] > 0 else None
        return self.model(x_num, x_cat)


def make_tabm_parameter_groups(model: nn.Module) -> list[dict]:
    zero_weight_decay_params = []
    default_params = []
    for module in model.modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if parameter_name.endswith('bias'):
                zero_weight_decay_params.append(parameter)
            else:
                default_params.append(parameter)
    return [
        {'params': default_params},
        {'params': zero_weight_decay_params, 'weight_decay': 0.0},
    ]


class TabMImplementation(NeuralTabularModelImplementation):
    def _make_model(self, n_num_features: int) -> nn.Module:
        return TabMNetwork(
            n_num_features=n_num_features,
            cat_cardinalities=self.preprocessor.cat_encoder.cardinalities,
            output_dim=self._output_dim(),
            d_block=self.params.get('d_block', 256),
            dropout=self.params.get('dropout', 0.1),
            tabm_k=self.params.get('tabm_k', 8),
            n_blocks=self.params.get('n_blocks', 2),
            arch_type=self.params.get('arch_type', 'tabm-mini'),
            share_training_batches=self.params.get(
                'share_training_batches', False),
        )

    def _make_optimizer(self):
        return torch.optim.AdamW(
            make_tabm_parameter_groups(self.model), lr=self.params.get('lr', 0.002),
            weight_decay=self.params.get('weight_decay', 0.0003))

    def _aggregate_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction.mean(dim=1)

    def _default_num_emb_n_bins(self) -> int:
        return 0 if self._is_classification else 16

    def _batch_indices(self, n_train: int, batch_size: int):
        if self.model.share_training_batches:
            return torch.randperm(n_train, device=self.device_).split(batch_size)
        member_permutations = torch.rand(
            (self.model.k, n_train), device=self.device_).argsort(dim=1)
        return [
            batch.transpose(0, 1).flatten()
            for batch in member_permutations.split(batch_size, dim=1)
        ]

    def _loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        flat_prediction_size = prediction.flatten(0, 1).shape[0]
        if len(target) != flat_prediction_size:
            k = prediction.shape[1]
            target = target.repeat_interleave(k)
        if self._is_classification:
            return F.cross_entropy(prediction.flatten(0, 1), target)
        return F.mse_loss(prediction.squeeze(-1).flatten(0, 1), target)

    def _problem_type(self, y) -> str:
        return 'regression'


class TabMClassifier(TabMImplementation, NeuralTabularClassificationImplementation):
    @property
    def _is_classification(self) -> bool:
        return True

    def _problem_type(self, y) -> str:
        return 'binary' if len(np.unique(y)) == 2 else 'multiclass'


class TabMRegressor(TabMImplementation):
    pass


class RTDLImplementation(NeuralTabularModelImplementation):
    def _default_num_emb_n_bins(self) -> int:
        return 0

    def _make_model(self, n_num_features: int) -> nn.Module:
        raise NotImplementedError()


class FTTransformerImplementation(RTDLImplementation):
    def _make_model(self, n_num_features: int) -> nn.Module:
        from rtdl_revisiting_models import FTTransformer
        return FTTransformer(
            n_cont_features=n_num_features,
            cat_cardinalities=[
                cardinality + 1 for cardinality in self.preprocessor.cat_encoder.cardinalities],
            d_out=self._output_dim(),
            n_blocks=self.params.get('n_blocks', 3),
            d_block=self.params.get('d_block', 64),
            attention_n_heads=self.params.get('attention_n_heads', 4),
            attention_dropout=self.params.get('attention_dropout', 0.1),
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=self.params.get(
                'ffn_d_hidden_multiplier', 4 / 3),
            ffn_dropout=self.params.get('ffn_dropout', 0.1),
            residual_dropout=self.params.get('residual_dropout', 0.0),
        )

    def _forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x_num = x_num if x_num.shape[-1] > 0 else None
        x_cat = x_cat if x_cat.shape[-1] > 0 else None
        return self.model(x_num, x_cat)


class FTTransformerClassifier(
    FTTransformerImplementation,
    NeuralTabularClassificationImplementation,
):
    @property
    def _is_classification(self) -> bool:
        return True


class FTTransformerRegressor(FTTransformerImplementation):
    pass


class ResNetImplementation(RTDLImplementation):
    def _batch_indices(self, n_train: int, batch_size: int):
        # BatchNorm1d needs at least two rows per training batch.
        if batch_size < 2:
            raise ValueError('ResNet requires at least two training rows per batch')
        batches = super()._batch_indices(n_train, batch_size)
        return batches[:-1] if len(batches[-1]) == 1 else batches

    def _make_model(self, n_num_features: int) -> nn.Module:
        from rtdl_revisiting_models import ResNet
        cat_features = sum(
            cardinality + 1 for cardinality in self.preprocessor.cat_encoder.cardinalities)
        d_in = max(n_num_features + cat_features, 1)
        return ResNet(
            d_in=d_in,
            d_out=self._output_dim(),
            n_blocks=self.params.get('n_blocks', 3),
            d_block=self.params.get('d_block', 128),
            d_hidden=None,
            d_hidden_multiplier=self.params.get('d_hidden_multiplier', 2.0),
            dropout1=self.params.get('dropout1', 0.1),
            dropout2=self.params.get('dropout2', 0.1),
        )

    def _forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = []
        if x_num.shape[-1] > 0:
            parts.append(x_num)
        if x_cat.shape[-1] > 0:
            parts.extend([
                F.one_hot(x_cat[:, idx], cardinality + 1).float()
                for idx, cardinality in enumerate(self.preprocessor.cat_encoder.cardinalities)
            ])
        if parts:
            x = torch.cat(parts, dim=1)
        else:
            x = torch.zeros((len(x_num), 1),
                            dtype=torch.float32, device=self.device_)
        return self.model(x)


class ResNetClassifier(ResNetImplementation, NeuralTabularClassificationImplementation):
    @property
    def _is_classification(self) -> bool:
        return True


class ResNetRegressor(ResNetImplementation):
    pass


class RealMLPImplementation(NeuralTabularModelImplementation):
    _excluded_params = {'device', 'n_jobs', 'enable_categorical'}

    @scoped_torch_threads
    def fit(self, input_data: TensorData):
        X = self._to_frame(input_data)
        y = self._encode_target(as_numpy(model_fit_target(input_data)))
        model_cls = self._model_cls()

        params = {
            k: v for k, v in self.params.to_dict().items()
            if k not in self._excluded_params
        }
        if params.get('predict_batch_size') == 'auto':
            params['predict_batch_size'] = max(
                min(int(8192 * 200 / max(len(X.columns), 1)), 8192), 64)

        self.model = model_cls(
            device=self._device(input_data),
            n_threads=determine_n_jobs(self.params.get('n_jobs', 1)),
            random_state=params.pop('random_state', 42),
            **params,
        )
        self.model.fit(X=X, y=pd.Series(y), cat_col_names=self.cat_col_names)
        return self

    def _model_cls(self):
        from pytabkit import RealMLP_TD_Regressor
        return RealMLP_TD_Regressor

    @scoped_torch_threads
    def predict(self, input_data: TensorData):
        prediction = self._decode_prediction(
            self.model.predict(self._to_frame(input_data)))
        return self._output(input_data, prediction)

    @scoped_torch_threads
    def predict_proba(self, input_data: TensorData):
        prediction = self.model.predict_proba(self._to_frame(input_data))
        return self._output(input_data, prediction)


class RealMLPClassifier(RealMLPImplementation, NeuralTabularClassificationImplementation):
    @property
    def _is_classification(self) -> bool:
        return True

    def _model_cls(self):
        from pytabkit import RealMLP_TD_Classifier
        return RealMLP_TD_Classifier


class RealMLPRegressor(RealMLPImplementation):
    pass
