"""Device-local row indices for stratified tensor hold-outs."""
from typing import Optional, Tuple

import torch

from fedot.core.data.split.validation_split import train_validation_indices


def stratified_split_indices(target: torch.Tensor, train_size: int,
                             random_seed: int = 42) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Stratified hold-out where both subsets contain every class.

    One random row of every class is reserved for the test part; the remaining
    rows are split by the shared training/validation splitter, which keeps every
    class in train. Multioutput rows are treated as joint strata. Return None when
    strata cannot support both subsets; the caller keeps its existing
    non-stratified policy. Seeds reproduce splits on the same device, not
    sklearn's random permutations.
    """
    count = len(target)
    device = target.device
    _, groups, counts = torch.unique(target, dim=0, return_inverse=True, return_counts=True)
    if min(train_size, count - train_size) < len(counts) or bool((counts < 2).any()):
        return None
    generator = torch.Generator(device=device).manual_seed(random_seed)
    order = torch.randperm(count, generator=generator, device=device)
    order = order[torch.argsort(groups[order], stable=True)]
    is_reserved = torch.zeros(count, dtype=torch.bool, device=device)
    is_reserved[torch.cumsum(counts, 0) - counts] = True
    reserved, rest = order[is_reserved], order[~is_reserved]
    train, test = train_validation_indices(target[rest], (count - train_size - len(counts)) / len(rest),
                                           stratify=True, random_seed=random_seed)
    if len(train) != train_size:
        return None
    test = torch.cat([reserved, rest[test]])
    return rest[train], test[torch.randperm(len(test), generator=generator, device=device)]
