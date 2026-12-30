from dataclasses import dataclass
from typing import Dict, List

import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.data.split.cv_folds import tensor_cv_indices
from fedot.core.operations.model import Model
from fedot.core.pipelines.node import PipelineNode


@dataclass(frozen=True)
class OOFSplit:
    fold_id: int
    train_ids: torch.Tensor
    test_ids: torch.Tensor


def get_oof_model_levels(root: PipelineNode) -> Dict[PipelineNode, int]:
    """Count model boundaries from the inputs; data operations keep the level."""
    levels = {}

    def visit(node):
        if node in levels:
            return levels[node]
        level = max((visit(parent) for parent in node._nodes_from_with_fixed_order()), default=0)
        levels[node] = level + int(isinstance(node.operation, Model))
        return levels[node]

    visit(root)
    return {node: level for node, level in levels.items() if isinstance(node.operation, Model)}


def build_oof_splits(data: TensorData,
                     cv_folds: int,
                     shuffle: bool = True,
                     stratify: bool = True,
                     random_seed: int = 42) -> List[OOFSplit]:
    return [OOFSplit(index, train, test) for index, (train, test) in enumerate(
        tensor_cv_indices(data, cv_folds, shuffle=shuffle, stratify=stratify, random_seed=random_seed))]
