"""Array-level extension boundary, independent of TensorData lifecycle."""
from dataclasses import dataclass
from typing import Optional, Protocol, Union

import numpy as np
import torch

Array = Union[np.ndarray, torch.Tensor]


class ModelImplementation(Protocol):
    def fit(self, features: Array, target: Optional[Array]) -> object: ...

    def predict(self, features: Array) -> Array: ...


class ProbabilisticModelImplementation(ModelImplementation, Protocol):
    """Model implementation with optional probability prediction support."""

    def predict_proba(self, features: Array) -> Array: ...


ExternalModelImplementation = ModelImplementation


class TransformImplementation(Protocol):
    def transform(self, features: Array) -> Array: ...


class FittableTransformImplementation(TransformImplementation, Protocol):
    def fit(self, features: Array, target: Optional[Array] = None) -> object: ...


@dataclass(frozen=True)
class ModelInput:
    features: Array
    target: Optional[Array] = None
    idx: Optional[Array] = None


@dataclass(frozen=True)
class TransformInput:
    features: Array
    target: Optional[Array] = None
    idx: Optional[Array] = None


@dataclass(frozen=True)
class ModelOutput:
    prediction: Array


@dataclass(frozen=True)
class TransformOutput:
    features: Array


@dataclass(frozen=True)
class TemporalTransformInput:
    """One history, never a hold-out target, for a supervised window transform."""

    features: Array
    horizon: int
    fit_stage: bool
    idx: Array


@dataclass(frozen=True)
class TemporalTransformOutput:
    """One row per window. idx is the zero-based start of its horizon."""

    features: Array
    target: Optional[Array]
    idx: Array


class TemporalTransformImplementation(Protocol):
    def transform_temporal(self, request: TemporalTransformInput) -> TemporalTransformOutput: ...
