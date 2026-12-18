from copy import copy
from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Tuple, TYPE_CHECKING

import torch

from fedot.core.pipelines.tensor_input import prepare_tensor_input
from fedot.core.data.tensor_data import TensorData
from fedot.core.data.tensor_data.row_operations import row_labels_equal, row_membership, row_positions, take_rows
from fedot.core.operations.model import Model
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof.oof_rules import OOFSplit, build_oof_splits, get_oof_model_levels

if TYPE_CHECKING:
    from fedot.core.pipelines.pipeline import Pipeline


@dataclass(frozen=True)
class CrossFitResult:
    """Aligned evaluation data, independent of temporary fitted fold models."""
    reference: TensorData
    predictions: Dict[str, TensorData]


@dataclass(frozen=True)
class NodeFoldResult:
    train_output: TensorData
    test_outputs: Dict[str, TensorData]


class PipelineOOFExecutor:
    """Cross-fit each model once per fold, reusing completed parent OOF outputs.

    Data operations remain fold-local: train and validation must use the same
    fitted scaler, projection or selector. They never trigger refitting a parent
    model. This evaluator does not change final pipeline fit or inference.
    """

    def __init__(self,
                 pipeline: 'Pipeline',
                 tensor_data: TensorData,
                 cv_folds: int,
                 n_jobs: int = 1,
                 random_seed: int = 42):
        if not isinstance(tensor_data, TensorData):
            raise TypeError('OOF execution requires TensorData.')
        self.pipeline = pipeline
        self.tensor_data = tensor_data
        if not isinstance(pipeline.root_node.operation, Model):
            raise ValueError('OOF pipeline evaluation requires a model at the root.')
        self._model_levels = get_oof_model_levels(pipeline.root_node)
        self._splits = {
            level: build_oof_splits(tensor_data, cv_folds=cv_folds, random_seed=random_seed + level)
            for level in sorted(set(self._model_levels.values()))
        }
        self.pipeline.replace_n_jobs_in_nodes(n_jobs)
        self._fit_id = 0

    def predict_oof(self, output_mode: str = 'default') -> TensorData:
        return self.predict_oof_modes((output_mode,))[output_mode]

    def predict_oof_modes(self, output_modes: Sequence[str]) -> Dict[str, TensorData]:
        """Produce all requested root outputs from the same fitted fold models."""
        self._fit_id = 0
        return self._predict_node_oof(self.pipeline.root_node, {}, tuple(dict.fromkeys(output_modes)))

    def _predict_node_oof(self, node: PipelineNode,
                          node_outputs: Dict[PipelineNode, Dict[str, TensorData]],
                          output_modes: Sequence[str] = ('default',)) -> Dict[str, TensorData]:
        if node in node_outputs:
            return node_outputs[node]
        fold_outputs = {mode: [] for mode in output_modes}
        for split in self._splits[self._model_levels[node]]:
            result = self._fit_node_for_fold(node, split, node_outputs, {}, output_modes)
            for mode in output_modes:
                fold_outputs[mode].append((split, result.test_outputs[mode]))
        outputs = {mode: self._merge_fold_outputs(folds) for mode, folds in fold_outputs.items()}
        node_outputs[node] = outputs
        return outputs

    def _fit_node_for_fold(self, node: PipelineNode, split: OOFSplit,
                           node_outputs: Dict[PipelineNode, Dict[str, TensorData]],
                           transforms: Dict[PipelineNode, NodeFoldResult],
                           output_modes: Sequence[str] = ('default',)) -> NodeFoldResult:
        train_input, test_input = self._build_node_inputs(node, split, node_outputs, transforms)
        # Own this fold's node state without copying or traversing its parents.
        # Standard node.fit handles timing, fitted_operation and parameter updates.
        fold_node = copy(node)
        fold_node.content = node.content.copy()
        fold_node.operation = copy(node.operation)
        fold_node.parameters = node.parameters
        fold_node.unfit()
        fold_id = self._next_fit_id()
        train_output = fold_node.fit(train_input, fold_id=fold_id, input_is_prepared=True)
        test_outputs = {}
        for mode in output_modes:
            test_outputs[mode] = fold_node.predict(
                test_input, output_mode=mode, fold_id=fold_id, input_is_prepared=True)
        return NodeFoldResult(train_output, test_outputs)

    def _build_node_inputs(self, node: PipelineNode, split: OOFSplit,
                           node_outputs: Dict[PipelineNode, Dict[str, TensorData]],
                           transforms: Dict[PipelineNode, NodeFoldResult]) -> Tuple[TensorData, TensorData]:
        if not node.nodes_from:
            if node.direct_set:
                raise ValueError('OOF pipeline evaluation does not support directly assigned node data yet.')
            return (self.tensor_data.subset_rows(split.train_ids),
                    self.tensor_data.subset_rows(split.test_ids))

        train_outputs, test_outputs = [], []
        parents = node._nodes_from_with_fixed_order()
        for parent in parents:
            if isinstance(parent.operation, Model):
                output = self._predict_node_oof(parent, node_outputs)['default']
                train_outputs.append(self._slice_output(output, split.train_ids))
                test_outputs.append(self._slice_output(output, split.test_ids))
            else:
                if parent not in transforms:
                    transforms[parent] = self._fit_node_for_fold(parent, split, node_outputs, transforms)
                train_outputs.append(transforms[parent].train_output)
                test_outputs.append(transforms[parent].test_outputs['default'])
        return (self._merge_parent_outputs(node, parents, train_outputs),
                self._merge_parent_outputs(node, parents, test_outputs))

    @staticmethod
    def _merge_parent_outputs(node: PipelineNode, parents: List[PipelineNode],
                              outputs: List[TensorData]) -> TensorData:
        return prepare_tensor_input(node.operation.operation_type, parents, outputs)

    def _merge_fold_outputs(self, fold_outputs: List[Tuple[OOFSplit, TensorData]]) -> TensorData:
        first = fold_outputs[0][1]
        count = len(self.tensor_data.features)
        prediction = first.predict.new_empty((count, *first.predict.shape[1:]))
        target = None if first.target is None else first.target.new_empty((count, *first.target.shape[1:]))
        for split, output in fold_outputs:
            positions = split.test_ids
            expected = take_rows(self.tensor_data.idx, positions)
            if not row_labels_equal(expected, output.idx):
                if (expected is None or output.idx is None or len(expected) != len(output.idx)
                        or not bool(row_membership(output.idx, expected, device=positions.device).all())):
                    raise ValueError('OOF predictions must preserve the validation row identities.')
                # Scatter reordered predictions directly to their source rows;
                # fold-local features and metadata do not need to be reordered.
                order = row_positions(expected, output.idx).to(positions.device)
                if len(torch.unique(order)) != len(positions):
                    raise ValueError('OOF predictions must preserve the validation row identities.')
                positions = positions.index_select(0, order)
            prediction.index_copy_(0, positions, output.predict)
            if target is not None:
                target.index_copy_(0, positions, output.target)
        # Fold-local feature spaces may differ (e.g. selected PCA width). Only
        # model predictions are stitched; the source owns row/feature metadata.
        return replace(self.tensor_data, predict=prediction, target=target, task=first.task, fingerprint=None)

    @staticmethod
    def _slice_output(output: TensorData, positions: torch.Tensor) -> TensorData:
        return output.subset_rows(positions)

    def _next_fit_id(self) -> int:
        fit_id = self._fit_id
        self._fit_id += 1
        return fit_id
