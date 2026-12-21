"""Row selection and alignment without moving tensor labels to host memory."""
import functools
from typing import Optional, Sequence

import numpy as np
import pandas as pd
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


def align_row_labels(labels: Sequence[torch.Tensor], main: int) -> Optional[tuple[torch.Tensor, ...]]:
    """Positions of the rows shared by all branches, in the order of the ``main`` branch.

    ``None`` means every branch already carries the main branch's labels in the
    same order, so no rows are selected (duplicates stay as they are). Otherwise
    rows are matched by label; a repeated label is paired by order of appearance:
    its k-th occurrence in the main branch matches its k-th occurrence in every
    other branch, and unmatched occurrences are dropped.
    Labels must be codes on one device (see ``row_label_codes``).
    """
    reference = labels[main]
    if all(branch.shape == reference.shape and torch.equal(branch, reference) for branch in labels):
        return None
    keys = _occurrence_keys(labels)
    reference = keys[main]
    keep = torch.ones_like(reference, dtype=torch.bool)
    for branch in keys:
        keep &= torch.isin(reference, branch)
    common = reference[keep]
    return tuple(row_positions(branch, common) for branch in keys)


def _occurrence_keys(labels: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Unique keys ``(label, occurrence number)`` of every row, comparable across branches."""
    sizes = [len(branch) for branch in labels]
    _, codes = torch.unique(torch.cat(labels), return_inverse=True)
    keys = []
    for branch in torch.split(codes, sizes):
        order = torch.argsort(branch, stable=True)
        _, counts = torch.unique_consecutive(branch[order], return_counts=True)
        starts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        occurrence = torch.empty_like(branch)
        occurrence[order] = torch.arange(len(branch), device=branch.device) - starts
        keys.append(branch * sum(sizes) + occurrence)
    return keys


def align_sampled_row_labels(labels: Sequence[torch.Tensor], origins: Sequence[Optional[torch.Tensor]],
                             reference: int) -> tuple[torch.Tensor, ...]:
    """Expand every branch to the sampled row layout of branch ``reference``.

    ``origins`` holds the original row label of every copy of a sampled branch
    and ``None`` for an ordinary branch. Sampled branches are matched by their
    individual copy labels, ordinary branches by the original label of each copy,
    so their rows repeat or drop as in the sample. Rows absent from any branch are
    dropped and the reference order is kept; matching requires unique labels.
    Labels and origins must be codes on one device (see ``row_label_codes``).
    """
    _require_unique_labels(labels)
    copies, copy_origins = labels[reference], origins[reference]
    keys = [copies if origin is not None else copy_origins for origin in origins]
    keep = torch.ones_like(copies, dtype=torch.bool)
    for branch, key in zip(labels, keys):
        keep &= torch.isin(key, branch)
    kept = torch.nonzero(keep, as_tuple=True)[0]
    positions = tuple(row_positions(branch, key[kept]) for branch, key in zip(labels, keys))
    for branch_positions, origin in zip(positions, origins):
        if origin is not None and not torch.equal(origin[branch_positions], copy_origins[kept]):
            raise ValueError('Sampled branches have incompatible row origins')
    return positions


def _require_unique_labels(labels: Sequence[torch.Tensor]):
    if any(torch.unique(branch).numel() != branch.numel() for branch in labels):
        raise ValueError('Branches with different rows cannot be aligned by duplicated row labels')


def row_label_codes(labels: Sequence, device) -> list[torch.Tensor]:
    """Comparable tensor codes for row labels of several branches.

    Numeric labels stay on ``device``; other host labels (e.g. strings) are
    factorized jointly, so equal labels in different branches get equal codes.
    """
    if all(isinstance(label, torch.Tensor) or np.asarray(label).dtype.kind in 'biuf' for label in labels):
        codes = [as_torch(label, device=device) for label in labels]
        dtype = functools.reduce(torch.promote_types, (code.dtype for code in codes))
        return [code.to(dtype) for code in codes]
    host = [np.asarray(as_numpy(label), dtype=object).reshape(-1) for label in labels]
    codes, _ = pd.factorize(np.concatenate(host))
    codes = torch.as_tensor(codes, device=device)
    return list(torch.split(codes, [len(label) for label in host]))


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
