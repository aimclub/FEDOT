"""Device-local row indices for stratified tensor hold-outs."""
from typing import Optional, Tuple

import torch

from fedot.core.data.split.validation_split import train_validation_indices


def stratified_split_indices(target: torch.Tensor, train_size: int,
                             random_seed: int = 42) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compatibility wrapper over the shared training/validation splitter.

    Multioutput rows are treated as joint strata. Return None when strata cannot
    support both subsets; the caller keeps its existing non-stratified policy.
    Seeds reproduce splits on the same device, not sklearn's random permutations.
    """
    count = len(target)
    _, counts = torch.unique(target, dim=0, return_counts=True)
    if min(train_size, count - train_size) < len(counts) or bool((counts < 2).any()):
        return None
    train, test = train_validation_indices(target, (count - train_size) / count,
                                           stratify=True, random_seed=random_seed)
    return (train, test) if len(train) == train_size else None
