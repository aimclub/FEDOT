"""Row selection and alignment without moving tensor labels to host memory."""
from typing import Sequence

import numpy as np
import torch

from fedot.core.backend.array_conversions import as_numpy, as_torch


def take_rows(value, positions: torch.Tensor):
    """Select aligned rows; host indices are needed only for host-backed fields."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.index_select(0, positions.to(value.device))
    positions = as_numpy(positions)
    if isinstance(value, np.ndarray):
        return value[positions]
    return [value[int(position)] for position in positions]


def common_row_indices(indices: Sequence[torch.Tensor]) -> torch.Tensor:
    """Intersect tensor row labels; preserve one branch's order, sort intersections."""
    common = indices[0]
    if len(indices) > 1:
        common = torch.unique(common, sorted=True)
        for labels in indices[1:]:
            common = common[torch.isin(common, labels.to(common.device))]
    return common


def _numeric_rows(first, second):
    if not all(isinstance(value, torch.Tensor) or np.asarray(value).dtype.kind in 'biuf'
               for value in (first, second)):
        return None
    device = next((value.device for value in (first, second) if isinstance(value, torch.Tensor)), None)
    return as_torch(first, device=device), as_torch(second, device=device)


def row_membership(labels, candidates, *, device) -> torch.Tensor:
    """Membership on the tensor device; string labels remain host-backed."""
    numeric = _numeric_rows(labels, candidates)
    if numeric is not None:
        return torch.isin(*numeric).to(device)
    return as_torch(np.isin(as_numpy(labels), as_numpy(candidates)), device=device)


def row_labels_equal(first, second) -> bool:
    """Compare row labels independently of their host/tensor representation."""
    numeric = _numeric_rows(first, second)
    if numeric is not None:
        return torch.equal(*numeric)
    return np.array_equal(as_numpy(first), as_numpy(second))


def row_positions(labels, selected) -> torch.Tensor:
    """Locate a known subset of labels, taking the last row for duplicate labels."""
    numeric = _numeric_rows(labels, selected)
    if numeric is None:
        positions = {label: pos for pos, label in enumerate(as_numpy(labels))}
        return torch.tensor([positions[label] for label in as_numpy(selected)], dtype=torch.long)
    labels, selected = numeric
    order = torch.argsort(labels, stable=True)
    positions = torch.searchsorted(labels[order], selected, right=True) - 1
    return order[positions]
