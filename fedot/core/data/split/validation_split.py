"""Tensor row indices for models' internal training/validation splits."""

import numpy as np
import torch

from fedot.core.backend.array_conversions import as_torch
from fedot.core.data.common.types import IndexType


def train_validation_indices(target: torch.Tensor, validation_fraction: float, *,
                             stratify: bool = False, random_seed: int = 42,
                             row_origin_idx: IndexType | torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Split rows on the target device using a local random generator.

    Stratification reserves one training row per class, then allocates remaining
    training rows proportionally. Singletons stay in train; validation need not
    contain every class. Rows of a multioutput target are treated as joint strata.
    Return all rows as train and empty validation when validation rounds to zero,
    there are fewer than three rows, or the requested train cannot hold every class.
    With row origins, split original objects before expanding their copies. Copies
    must share a target; the requested fraction then refers to objects, not rows.
    """
    if not 0 <= validation_fraction < 1:
        raise ValueError('validation_fraction must be in [0, 1)')
    samples_count = len(target)
    device = target.device
    if row_origin_idx is not None:
        origins = row_origin_idx
        if not isinstance(origins, torch.Tensor):
            origins = np.asarray(origins)
            if origins.dtype.kind not in 'biuf':
                origins = np.unique(origins, return_inverse=True)[1]
        origins = as_torch(origins, device=device)
        labels, inverse = torch.unique(origins, return_inverse=True)
        if len(labels) < samples_count:
            rows = torch.arange(samples_count, device=device)
            representatives = torch.empty(len(labels), dtype=torch.long, device=device).scatter_(0, inverse, rows)
            train, _ = train_validation_indices(target[representatives], validation_fraction,
                                                stratify=stratify, random_seed=random_seed)
            in_train = torch.zeros(len(labels), dtype=torch.bool, device=device)
            in_train[train] = True
            mask = in_train[inverse]
            return rows[mask], rows[~mask]
    generator = torch.Generator(device=device).manual_seed(random_seed)
    indices = torch.randperm(samples_count, generator=generator, device=device)
    validation_count = min(round(samples_count * validation_fraction), samples_count - 1)
    if validation_count <= 0 or samples_count < 3:
        return indices, indices.new_empty(0)
    train_count = samples_count - validation_count
    if not stratify:
        return indices[validation_count:], indices[:validation_count]

    _, groups, counts = torch.unique(target, dim=0, return_inverse=True, return_counts=True)
    classes_count = len(counts)
    if train_count < classes_count:
        return indices, indices.new_empty(0)

    # Reserve one row per class; apportion the rest by largest remainder.
    remaining_count = samples_count - classes_count
    numerators = (counts - 1) * (train_count - classes_count)
    allocation = 1 + numerators // remaining_count
    remainder = train_count - allocation.sum()
    ties = torch.randperm(classes_count, device=device, generator=generator)
    priority = ties[torch.argsort(numerators[ties] % remaining_count, descending=True, stable=True)]
    allocation[priority] += (torch.arange(classes_count, device=device) < remainder).long()

    grouped = indices[torch.argsort(groups[indices], stable=True)]
    group = groups[grouped]
    rank = torch.arange(samples_count, device=device) - (counts.cumsum(0) - counts)[group]
    train_offsets = allocation.cumsum(0) - allocation
    validation_counts = counts - allocation
    validation_offsets = validation_counts.cumsum(0) - validation_counts
    # Scatter into fixed-size parts without copying counts to the host.
    destination = torch.where(rank < allocation[group], train_offsets[group] + rank,
                              train_count + validation_offsets[group] + rank - allocation[group])
    indices = torch.empty_like(indices).scatter_(0, destination, grouped)
    train = indices[:train_count][torch.randperm(train_count, device=device, generator=generator)]
    validation = indices[train_count:][torch.randperm(validation_count, device=device, generator=generator)]
    return train, validation
