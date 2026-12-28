import inspect
import math
import os
import time
from contextlib import contextmanager
from numbers import Real
from typing import Optional

import numpy as np
import torch
from catboost import CatBoostClassifier, CatBoostError, CatBoostRegressor, FeaturesData, Pool
from lightgbm import LGBMClassifier, LGBMRegressor
from lightgbm.basic import LightGBMError
from lightgbm.callback import EarlyStopException as LGBMEarlyStopException
from matplotlib import pyplot as plt
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from xgboost import XGBClassifier, XGBRegressor
from xgboost.callback import TrainingCallback

from fedot.core.backend.backend import Backend
from fedot.core.backend.array_conversions import as_numpy, as_torch
from fedot.core.data.prepared_data.prepared_data import PreparedData
from fedot.core.data.split.data_split import train_test_tensor_data_setup
from fedot.core.data.split.validation_split import train_validation_indices
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.base import ModelImplementation
from fedot.core.operations.model_target_rules import model_fit_target
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.operations.operation_execution import prepare_device_params
from fedot.core.repository.tasks import TaskTypesEnum
from fedot.core.utils import default_fedot_data_dir, is_multi_output_target
from fedot.preprocessing.methods.categorical_encoding import LabelEncoder


@contextmanager
def _rejected_by_library(library: str, error_type: type):
    """A library refusing the data or parameters (e.g. a tweedie objective on negative targets) is a failed fit
    of this candidate, reported as ValueError like XGBoost's own errors, not an unexpected crash of the search."""
    try:
        yield
    except error_type as error:
        raise ValueError(f'{library} rejected the data or parameters: {error}') from error


_XGBOOST_CALLBACKS_IN_FIT = 'callbacks' in inspect.signature(XGBClassifier.fit).parameters


def _positive_seconds(seconds) -> float:
    if isinstance(seconds, bool) or not isinstance(seconds, Real) or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('fit_time_limit must be a positive finite number')
    return float(seconds)


class _FitTimeLimitCallback(TrainingCallback):
    """Stop XGBoost at a fit deadline and optionally compensate a short horizon.

    The learning-rate adjustment is opt-in. It measures steady-state iteration
    throughput after a small warm-up and raises eta once only when the fit is
    projected to complete materially fewer trees than requested.
    """

    def __init__(self, seconds: Real, *, learning_rate=None, maximum_rounds=None,
                 adaptive_learning_rate=False):
        super().__init__()
        self.seconds = _positive_seconds(seconds)
        self.learning_rate = learning_rate
        self.maximum_rounds = maximum_rounds
        self.adaptive_learning_rate = bool(adaptive_learning_rate)
        self.deadline = None
        self.started_at = None
        self.iteration_starts = []
        self.projected_rounds = None
        self.adjusted_learning_rate = None

        if self.adaptive_learning_rate:
            if isinstance(learning_rate, bool) or not isinstance(learning_rate, Real) \
                    or not np.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError('learning_rate must be a positive finite number')
            if isinstance(maximum_rounds, bool) or not isinstance(maximum_rounds, Real) \
                    or not np.isfinite(maximum_rounds) or int(maximum_rounds) != maximum_rounds or maximum_rounds <= 0:
                raise ValueError('maximum_rounds must be a positive integer')
            self.learning_rate = float(learning_rate)
            self.maximum_rounds = int(maximum_rounds)

    def before_training(self, model):
        self.started_at = time.monotonic()
        self.deadline = self.started_at + self.seconds
        self.iteration_starts = []
        self.projected_rounds = None
        self.adjusted_learning_rate = None
        return model

    def before_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        if not self.adaptive_learning_rate:
            return bool(epoch > 0 and self.deadline is not None and time.monotonic() >= self.deadline)
        now = time.monotonic()
        if epoch > 0 and self.deadline is not None and now >= self.deadline:
            return True
        self._adjust_learning_rate(model, epoch, now)
        return False

    def _adjust_learning_rate(self, model, epoch: int, now: float):
        self.iteration_starts.append(now)
        warmup_rounds = 16
        if epoch != warmup_rounds:
            return
        measured_round_times = np.diff(self.iteration_starts[4:])
        if measured_round_times.size == 0:
            return
        seconds_per_round = float(np.median(measured_round_times))
        if not np.isfinite(seconds_per_round) or seconds_per_round <= 0:
            return
        remaining_seconds = max(self.seconds - (now - self.started_at), 0.0)
        additional_rounds = int(remaining_seconds / (1.15 * seconds_per_round))
        self.projected_rounds = min(self.maximum_rounds, epoch + additional_rounds)
        if not warmup_rounds < self.projected_rounds <= 220:
            return
        target_learning_rate = min(0.2, self.learning_rate * math.sqrt(
            (self.maximum_rounds - warmup_rounds) / (self.projected_rounds - warmup_rounds)))
        if target_learning_rate <= self.learning_rate:
            return
        self.adjusted_learning_rate = target_learning_rate
        model.set_param({'eta': target_learning_rate})

    def after_training(self, model):
        self.deadline = None
        self.started_at = None
        return model


class _LightGBMFitTimeLimitCallback:
    """Interrupt LightGBM after a positive wall-clock fit allowance."""

    order = 10
    before_iteration = False

    def __init__(self, seconds: Real):
        self.seconds = _positive_seconds(seconds)
        self.deadline = time.monotonic() + self.seconds
        self.stopped = False

    def __call__(self, env):
        if env.iteration > 0 and time.monotonic() >= self.deadline:
            self.stopped = True
            raise LGBMEarlyStopException(env.iteration, env.evaluation_result_list)


class _CatBoostFitTimeLimitCallback:
    """Stop CatBoost after a positive wall-clock fit allowance."""

    def __init__(self, seconds: Real):
        self.seconds = _positive_seconds(seconds)
        self.deadline = None
        self.stopped = False

    def after_iteration(self, info) -> bool:
        now = time.monotonic()
        # CatBoost callbacks have no before-training hook. Iteration numbering
        # restarts at one for a repeated fit, which also resets this callback.
        if self.deadline is None or info.iteration <= 1:
            self.deadline = now + self.seconds
            self.stopped = False
            return True
        self.stopped = now >= self.deadline
        return not self.stopped


class BoostingImplementation(ModelImplementation):
    """Shared TensorData preparation; numerical work stays in Torch until the library boundary.

    ``fit_time_limit`` (seconds) stops the native training loop; ``Pipeline.fit`` sets it for a timed fit.
    """

    _operation_params = ('use_eval_set', 'enable_categorical', 'fit_time_limit')

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model_params = {key: value for key, value in self.params.to_dict().items()
                             if key not in self._operation_params}
        self.model = None
        self.features_names = None
        self.classes_ = None
        self._categorical_idx = []
        self._category_encoder = LabelEncoder()

    def _training_data(self, data: TensorData):
        self.features_names = data.features_names
        self.classes_ = torch.unique(data.target) if data.task.task_type == TaskTypesEnum.classification else None
        if not self.params.get('use_eval_set') or is_multi_output_target(data):
            return data, None
        if self.classes_ is None and data.row_origin_idx is None:
            return train_test_tensor_data_setup(data)
        count = len(data.features)
        # Preserve the previous floor(0.8 * N) training size; the shared helper
        # rounds a validation fraction and also handles tiny training datasets.
        validation_fraction = (count - max(1, int(count * .8))) / count
        train, evaluation = train_validation_indices(data.target, validation_fraction,
                                                     stratify=self.classes_ is not None,
                                                     row_origin_idx=data.row_origin_idx)
        # The existing eval policy requires all classes (in particular for AUC).
        # A singleton stays in train, so its validation split must be disabled.
        if not len(evaluation) or (self.classes_ is not None and
                                   not torch.equal(torch.unique(data.target[evaluation]), self.classes_)):
            return data, None
        return data.subset_rows(train), data.subset_rows(evaluation)

    def prepare_categorical_features(self, features, *, fit: bool = False):
        """Use the source encoder's vocabulary; unknown categories remain missing for the library."""
        prepared = PreparedData(features=features.copy())
        # Original strings live in a host sidecar, independent of the feature tensor device.
        with Backend().override('cpu'):
            if fit:
                self._category_encoder.fit(prepared, list(range(features.shape[1])))
            encoded = self._category_encoder.transform(prepared).features.astype(np.float32)
        for column, unknown in self._category_encoder.unknown_labels_.items():
            encoded[encoded[:, column] == unknown, column] = np.nan
        return encoded

    def _feature_tensor(self, data: TensorData, *, fit: bool = False):
        if not self.params.get('enable_categorical'):
            if fit:
                self._categorical_idx = []
            return data.features
        original = data.get_not_encoded_data()
        width = original.numerical_features.shape[1]
        if fit:
            self.features_names = original.features_names
            self._categorical_idx = list(range(width, width + original.categorical_features.shape[1]))
        if original.categorical_features.shape[1] == 0:
            return original.numerical_features
        encoded = self.prepare_categorical_features(original.categorical_features, fit=fit)
        categories = as_torch(encoded, device=data.device, dtype=data.features.dtype)
        return torch.cat((original.numerical_features, categories), dim=1)

    def _prepare_target(self, data: TensorData):
        return as_numpy(model_fit_target(data))

    @staticmethod
    def _prepare_prediction(prediction, data: TensorData):
        if isinstance(prediction, list):
            return torch.stack([as_torch(part, device=data.device) for part in prediction], dim=1)
        return as_torch(prediction, device=data.device)

    def predict(self, data: TensorData) -> torch.Tensor:
        return self._prepare_prediction(self.model.predict(self._prepare_features(data)), data)

    def predict_proba(self, data: TensorData) -> torch.Tensor:
        return self._prepare_prediction(self.model.predict_proba(self._prepare_features(data)), data)


class FedotXGBoostImplementation(BoostingImplementation):
    _operation_params = ('use_eval_set', 'fit_time_limit', 'fit_time_limit_adaptive_learning_rate')

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.fit_callbacks = list(self.model_params.get('callbacks') or [])
        fit_time_limit = self.params.get('fit_time_limit')
        if fit_time_limit is not None:
            self.fit_callbacks.append(_FitTimeLimitCallback(
                fit_time_limit,
                learning_rate=self.model_params.get('learning_rate'),
                maximum_rounds=self.model_params.get('n_estimators'),
                adaptive_learning_rate=self.params.get('fit_time_limit_adaptive_learning_rate', False)))
        if self.fit_callbacks:
            if _XGBOOST_CALLBACKS_IN_FIT:
                self.model_params.pop('callbacks', None)
            else:
                self.model_params['callbacks'] = self.fit_callbacks

    def _fit_callback_params(self) -> dict:
        return {'callbacks': self.fit_callbacks} if _XGBOOST_CALLBACKS_IN_FIT and self.fit_callbacks else {}

    @staticmethod
    def prepare_execution_params(params, device):
        requested = params.get('device')
        if isinstance(requested, str) and requested.startswith('gpu'):
            # XGBoost accepts ``gpu[:ordinal]`` as an alias of ``cuda[:ordinal]``.
            params.update(device='cuda' + requested[len('gpu'):])
        params = prepare_device_params(params, device)
        if device.type == 'cuda' and params.get('tree_method', 'auto') == 'auto':
            params.update(tree_method='hist')
        return params

    @property
    def _model_device(self) -> torch.device:
        return torch.device((self.model.get_params().get('device') or 'cpu').replace('gpu', 'cuda'))

    def _prepare_features(self, data: TensorData, *, fit: bool = False):
        features = self._feature_tensor(data, fit=fit)
        if fit:
            types = ['c' if pos in self._categorical_idx else 'q' for pos in range(features.shape[1])]
            self.model.set_params(feature_types=types)
        return as_torch(features, device=self._model_device, contiguous=True)

    def _prepare_target(self, data: TensorData):
        return as_torch(model_fit_target(data), device=self._model_device, contiguous=True)

    def _predict(self, data: TensorData, *, probabilities: bool) -> torch.Tensor:
        features = self._prepare_features(data)
        if not features.is_cuda or self.model.booster == 'gblinear':
            method = self.model.predict_proba if probabilities else self.model.predict
            return self._prepare_prediction(method(features), data)

        booster = self.model.get_booster()
        best_iteration = booster.attr('best_iteration')
        iterations = (0, int(best_iteration) + 1) if best_iteration is not None else (0, 0)
        softmax = probabilities and self.model.objective == 'multi:softmax'
        prediction = booster.inplace_predict(features, iteration_range=iterations, missing=self.model.missing,
                                             predict_type='margin' if softmax else 'value')
        prediction = as_torch(prediction)
        if self.classes_ is not None:
            if probabilities:
                if softmax:
                    prediction = prediction.softmax(dim=1)
                elif prediction.ndim == 1:
                    prediction = torch.stack((1 - prediction, prediction), dim=1)
            elif prediction.ndim > 1 and self.model.n_classes_ != 2:
                prediction = prediction.argmax(dim=1)
            elif prediction.ndim > 1 and prediction.shape[1] != 1:
                # Match sklearn's multilabel output, including its float64 dtype.
                prediction = (prediction > .5).to(torch.float64)
            elif self.model.objective == 'multi:softmax':
                prediction = prediction.to(torch.int32)
            else:
                prediction = (prediction > .5).to(torch.int64)
        return as_torch(prediction, device=data.device)

    def predict(self, data: TensorData) -> torch.Tensor:
        return self._predict(data, probabilities=False)

    def predict_proba(self, data: TensorData) -> torch.Tensor:
        return self._predict(data, probabilities=True)

    def fit(self, data: TensorData):
        train, evaluation = self._training_data(data)
        features = self._prepare_features(train, fit=True)
        target = self._prepare_target(train)
        if evaluation is not None:
            self.model.eval_metric = self.set_eval_metric(self.classes_)
            eval_set = [(self._prepare_features(evaluation), self._prepare_target(evaluation))]
        else:
            self.model.early_stopping_rounds = None
            self.params.update(early_stopping_rounds=None)
            eval_set = None
        self.model.fit(features, target, eval_set=eval_set, verbose=self.model_params['verbosity'],
                       **self._fit_callback_params())
        return self.model

    @staticmethod
    def set_eval_metric(classes):
        if classes is None:
            return 'rmse'
        return 'auc' if len(classes) < 3 else 'mlogloss'

    def get_feature_importance(self) -> list:
        return self.model.feature_importances_

    def plot_feature_importance(self, importance_type='weight'):
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        plot_feature_importance(list(scores), list(scores.values()))


class FedotXGBoostClassificationImplementation(FedotXGBoostImplementation):
    """XGBoost accepts only class labels ``0..K-1``, unlike the other classifiers, which encode labels themselves.
    The model is fitted on the positions of the labels in ``classes_`` and predicts the original labels."""

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = XGBClassifier(**self.model_params)

    def _prepare_target(self, data: TensorData):
        target = super()._prepare_target(data)
        return torch.searchsorted(self.classes_.to(target.device), target.contiguous())

    def predict(self, data: TensorData) -> torch.Tensor:
        positions = super().predict(data)
        return self.classes_.to(positions.device)[positions.long()].to(positions.dtype)


class FedotXGBoostRegressionImplementation(FedotXGBoostImplementation):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = XGBRegressor(**self.model_params)


class FedotLightGBMImplementation(BoostingImplementation):
    @staticmethod
    def prepare_execution_params(params, device):
        key = 'device' if 'device' in params.keys() and 'device_type' not in params.keys() else 'device_type'
        requested = params.get(key)
        allowed = {'gpu', 'cuda'} if device.type == 'cuda' else {'cpu'}
        if requested is not None and requested not in allowed:
            raise ValueError(f'LightGBM {key}={requested!r} conflicts with selected execution {str(device)!r}.')
        params.update(**{key: requested or ('gpu' if device.type == 'cuda' else 'cpu')})
        if device.type == 'cuda':
            if params.get('gpu_device_id', device.index) != device.index:
                raise ValueError('LightGBM gpu_device_id must match the selected TensorData device.')
            params.update(gpu_device_id=device.index)
        return params

    def _prepare_features(self, data: TensorData, *, fit: bool = False):
        return as_numpy(self._feature_tensor(data, fit=fit))

    def fit(self, data: TensorData):
        train, evaluation = self._training_data(data)
        features = self._prepare_features(train, fit=True)
        target = self._prepare_target(train)
        with _rejected_by_library('LightGBM', LightGBMError):
            if evaluation is not None:
                self.model.fit(features, target,
                               eval_set=[(self._prepare_features(evaluation), self._prepare_target(evaluation))],
                               eval_metric=self.set_eval_metric(self.classes_),
                               categorical_feature=self._categorical_idx, callbacks=self._fit_callbacks())
            else:
                self.model.set_params(early_stopping_rounds=None)
                self.params.update(early_stopping_rounds=None)
                if is_multi_output_target(data):
                    wrapper = (MultiOutputClassifier if data.task.task_type == TaskTypesEnum.classification
                               else MultiOutputRegressor)
                    self.model = wrapper(self.model)
                self.model.fit(features, target, categorical_feature=self._categorical_idx,
                               callbacks=self._fit_callbacks())
        return self.model

    def _fit_callbacks(self) -> list:
        fit_time_limit = self.params.get('fit_time_limit')
        return [] if fit_time_limit is None else [_LightGBMFitTimeLimitCallback(fit_time_limit)]

    @staticmethod
    def set_eval_metric(classes):
        if classes is None:
            return ''
        return 'binary_logloss' if len(classes) < 3 else 'multi_logloss'

    def plot_feature_importance(self):
        plot_feature_importance(self.features_names, self.model.feature_importances_)


class FedotLightGBMClassificationImplementation(FedotLightGBMImplementation):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = LGBMClassifier(**self.model_params)


class FedotLightGBMRegressionImplementation(FedotLightGBMImplementation):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = LGBMRegressor(**self.model_params)


class FedotCatBoostImplementation(BoostingImplementation):
    # CatBoost takes n_jobs as thread_count and callbacks in fit
    _operation_params = ('n_jobs', 'use_eval_set', 'enable_categorical', 'callbacks', 'fit_time_limit')

    @staticmethod
    def prepare_execution_params(params, device):
        task_type = 'GPU' if device.type == 'cuda' else 'CPU'
        if params.get('task_type', task_type) != task_type:
            raise ValueError(f'CatBoost task_type conflicts with selected execution {str(device)!r}.')
        params.update(task_type=task_type)
        if device.type == 'cuda':
            if str(params.get('devices', device.index)) != str(device.index):
                raise ValueError('CatBoost devices must match the selected TensorData device.')
            params.update(devices=str(device.index))
        return params

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.params.update(thread_count=self.params.get('n_jobs'))
        self.model_params['thread_count'] = self.params.get('n_jobs')
        self.fit_callbacks = list(self.params.get('callbacks') or [])
        fit_time_limit = self.params.get('fit_time_limit')
        if fit_time_limit is not None:
            self.fit_callbacks.append(_CatBoostFitTimeLimitCallback(fit_time_limit))

    def prepare_categorical_features(self, features, *, fit: bool = False):
        """CatBoost requires strings/integers; normalized missing categories become the string nan."""
        return features.astype(str).astype(object)

    def _prepare_features(self, data: TensorData, *, with_target: bool = False):
        if self.params.get('enable_categorical'):
            original = data.get_not_encoded_data()
            numerical = as_numpy(original.numerical_features, dtype=np.float32)
            categories = self.prepare_categorical_features(original.categorical_features)
            width = numerical.shape[1]
            names = original.features_names
            has_numerical, has_categorical = width > 0, categories.shape[1] > 0
            features = FeaturesData(num_feature_data=numerical if has_numerical else None,
                                    cat_feature_data=categories if has_categorical else None,
                                    num_feature_names=names[:width] if names is not None and has_numerical else None,
                                    cat_feature_names=names[width:] if names is not None and has_categorical else None)
            names = None
        else:
            features = as_numpy(data.features)
            names = data.features_names
        return Pool(features, label=self._prepare_target(data) if with_target else None,
                    feature_names=names)

    def fit(self, data: TensorData):
        train, evaluation = self._training_data(data)
        with _rejected_by_library('CatBoost', CatBoostError):
            train_pool = self._prepare_features(train, with_target=True)
            self.features_names = train_pool.get_feature_names()
            if evaluation is not None:
                self.model.fit(train_pool, eval_set=self._prepare_features(evaluation, with_target=True),
                               **self._fit_callback_params())
            else:
                for name in ('early_stopping_rounds', 'od_type', 'od_pval'):
                    self.model._init_params.pop(name, None)
                self.model._init_params['use_best_model'] = False
                self.params.update(use_best_model=False)
                self.model.fit(train_pool, **self._fit_callback_params())
        return self.model

    def _fit_callback_params(self) -> dict:
        return {'callbacks': self.fit_callbacks} if self.fit_callbacks else {}

    def save_model(self, model_name: str = 'catboost'):
        save_path = os.path.join(default_fedot_data_dir(), f'catboost/{model_name}.cbm')
        self.model.save_model(save_path, format='cbm')

    def load_model(self, path):
        self.model = type(self.model)()
        self.model.load_model(path)

    def get_feature_importance(self):
        return self.model.get_feature_importance(prettified=True)

    def plot_feature_importance(self):
        plot_feature_importance(self.model.feature_names_, self.model.feature_importances_)


class FedotCatBoostClassificationImplementation(FedotCatBoostImplementation):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = CatBoostClassifier(**self.model_params)


class FedotCatBoostRegressionImplementation(FedotCatBoostImplementation):
    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.model = CatBoostRegressor(**self.model_params)


def plot_feature_importance(feature_names, feature_importance):
    importance = np.asarray(list(feature_importance))
    names = np.asarray(feature_names if feature_names is not None else np.arange(len(importance)))
    selected = np.flatnonzero(importance > .1)
    selected = selected[np.argsort(importance[selected])]
    plt.figure(figsize=(16, 9))
    plt.barh(names[selected], importance[selected])
    plt.title('Feature Importance')
    plt.show()
