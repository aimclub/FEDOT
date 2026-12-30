from dataclasses import replace
from itertools import combinations, combinations_with_replacement
import random
from typing import Optional

import torch

from fedot.core.data.prepared_data.prepared_data import PreparedData
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.base import TensorDataOperationImplementation
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.preprocessing.methods.scaling_normalization import StandartScaling, MinMaxNormalization


def non_binary_columns(features: torch.Tensor) -> torch.Tensor:
    """Fit the historical <=2 unique-values exclusion, counting NaN once."""
    values = features.sort(dim=0).values
    different = values[1:] != values[:-1]
    both_nan = torch.isnan(values[1:]) & torch.isnan(values[:-1])
    counts = (different & ~both_nan).sum(dim=0) + 1
    return torch.nonzero(counts > 2, as_tuple=True)[0]


class ScalingImplementation(TensorDataOperationImplementation):
    """Torch standard scaling, retaining binary columns and their positions."""

    handler_type = StandartScaling

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        options = self.params.to_dict()
        # TensorData operations own their transformed features, regardless of sklearn's copy flag.
        options.pop('copy', None)
        self.operation = self.handler_type(**options)
        self.ids_to_process = None

    def fit(self, data: TensorData):
        self.ids_to_process = non_binary_columns(data.features)
        if self.ids_to_process.numel():
            features = data.features if data.features.is_floating_point() else data.features.to(torch.float64)
            self.operation.fit(PreparedData(features=features), self.ids_to_process)
        return self

    def transform(self, data: TensorData) -> TensorData:
        features = data.features.clone()
        if self.ids_to_process.numel():
            if not features.is_floating_point():
                features = features.to(torch.float64)
            features = self.operation.transform(PreparedData(features=features)).features
        features = torch.nan_to_num(features, nan=0, posinf=0, neginf=0)
        return replace(data, features=features, predict=None, fingerprint=None)


class NormalizationImplementation(ScalingImplementation):
    """Torch min-max normalization with the same fitted binary-column policy."""

    handler_type = MinMaxNormalization


class PolyFeaturesImplementation(TensorDataOperationImplementation):
    """Native Torch polynomial features, preserving the original column order.

    At most ten source columns are sampled, as in the historical implementation.
    Binary columns are retained but do not participate in generated monomials.
    Only small combinatorial index metadata is built in Python.
    """

    def __init__(self, params: Optional[OperationParameters] = None):
        super().__init__(params)
        self.th_columns = 10
        self.columns_to_take = None
        self.retained_columns = None
        self.terms = None
        self.term_groups = None
        self.has_non_binary_columns = False

    def fit(self, data: TensorData):
        width = data.features.shape[1]
        self.columns_to_take = random.sample(range(width), self.th_columns) if width > self.th_columns else None
        columns = self.columns_to_take if self.columns_to_take is not None else list(range(width))
        selected = data.features[:, columns]
        indices = non_binary_columns(selected)
        # Column numbers are metadata; feature values never leave the input device.
        active = [columns[int(index)] for index in indices]
        self.has_non_binary_columns = bool(active)
        binary = [column for column in columns if column not in active]
        if active and not torch.isfinite(data.features[:, active]).all():
            raise ValueError('Polynomial features require finite non-binary columns.')
        degree = self.params.get('degree', 2)
        low, high = degree if isinstance(degree, tuple) else (0, degree)
        if low < 0 or high < low:
            raise ValueError('Polynomial degree must satisfy 0 <= min_degree <= max_degree.')
        combine = combinations if self.params.get('interaction_only', False) else combinations_with_replacement
        terms = [(column,) for column in binary]
        terms.extend(term for power in range(max(1, low), high + 1) for term in combine(active, power))
        if self.columns_to_take is not None:
            self.retained_columns = list(range(width))
            self.terms = terms[len(columns):]
        else:
            self.retained_columns = sorted(term[0] for term in terms if len(term) == 1)
            self.terms = [term for term in terms if len(term) > 1]
        if not self.retained_columns and not self.terms:
            raise ValueError('Polynomial features with include_bias=False produce an empty feature set.')
        self.term_groups = [torch.tensor([term for term in self.terms if len(term) == power],
                                         dtype=torch.long, device=data.device)
                            for power in sorted({len(term) for term in self.terms})]
        return self

    def transform(self, data: TensorData) -> TensorData:
        source = data.features
        if self.has_non_binary_columns and not source.is_floating_point():
            source = source.to(torch.float64)
        blocks = [source[:, self.retained_columns]]
        blocks.extend(source[:, group.to(data.device)].prod(dim=-1) for group in self.term_groups)
        features = torch.nan_to_num(torch.cat(blocks, dim=1), nan=0, posinf=0, neginf=0)
        retained = self.retained_columns
        mapping = {pos: data.idx_mapping.get(column, column) for pos, column in enumerate(retained)}
        first_derived = max(data.idx_mapping.values(), default=data.features.shape[1] - 1) + 1
        mapping.update({len(retained) + pos: first_derived + pos for pos in range(len(self.terms))})
        categorical = [pos for pos, column in enumerate(retained) if column in data.categorical_idx]
        names = None
        if data.features_names is not None:
            names = [data.features_names[column] for column in retained]
            names += [' '.join(str(data.features_names[column]) for column in term) for term in self.terms]
            names = unique_names(names)
        return replace(data, features=features, predict=None, idx_mapping=mapping,
                       categorical_idx=categorical,
                       numerical_idx=[pos for pos in range(features.shape[1]) if pos not in categorical],
                       features_names=names, fingerprint=None)


def unique_names(names: list) -> list:
    """Suffix repeated names: a product named like an input column (e.g. after a second polynomial step) must
    stay distinguishable, as models such as CatBoost reject repeated feature names."""
    seen, result = set(), []
    for name in names:
        candidate, number = name, 1
        while candidate in seen:
            number += 1
            candidate = f'{name}_{number}'
        seen.add(candidate)
        result.append(candidate)
    return result
