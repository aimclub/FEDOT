from copy import copy, deepcopy
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import torch

from fedot.core.data.input_data.data import InputData, OutputData
from fedot.core.data.merge.data_merger import DataMerger
from fedot.core.data.split.data_split import _split_input_data_by_indexes
from fedot.core.data.tensor_data import TensorData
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

    @classmethod
    def from_legacy(cls, reference: InputData, predictions: Dict[str, OutputData]) -> 'CrossFitResult':
        """Temporary adaptation at the legacy executor boundary, shared by all metrics."""
        def tensor_data(data, prediction=None):
            return TensorData(
                idx=np.asarray(data.idx), features=torch.as_tensor(np.asarray(data.features)),
                target=None if data.target is None else torch.as_tensor(np.asarray(data.target)),
                predict=prediction, task=data.task, data_type=data.data_type)

        return cls(tensor_data(reference), {
            mode: tensor_data(output, torch.as_tensor(np.asarray(output.predict)))
            for mode, output in predictions.items()
        })


@dataclass(frozen=True)
class NodeFoldResult:
    train_output: OutputData
    test_outputs: Dict[str, OutputData]


class PipelineOOFExecutor:
    """Cross-fit each model once per fold, reusing completed parent OOF outputs.

    Data operations remain fold-local: train and validation must use the same
    fitted scaler, projection or selector. They never trigger refitting a parent
    model. This evaluator does not change final pipeline fit or inference.
    """

    def __init__(self,
                 pipeline: 'Pipeline',
                 input_data: InputData,
                 cv_folds: int,
                 n_jobs: int = 1,
                 random_seed: int = 42):
        self.pipeline = pipeline
        self.input_data = input_data
        if not isinstance(pipeline.root_node.operation, Model):
            raise ValueError('OOF pipeline evaluation requires a model at the root.')
        self._model_levels = get_oof_model_levels(pipeline.root_node)
        self._splits = {
            level: build_oof_splits(input_data, cv_folds=cv_folds, random_seed=random_seed + level)
            for level in sorted(set(self._model_levels.values()))
        }
        self.pipeline.replace_n_jobs_in_nodes(n_jobs)
        self._fit_id = 0

    def predict_oof(self, output_mode: str = 'default') -> OutputData:
        return self.predict_oof_modes((output_mode,))[output_mode]

    def predict_oof_modes(self, output_modes: Sequence[str]) -> Dict[str, OutputData]:
        """Produce all requested root outputs from the same fitted fold models."""
        self._fit_id = 0
        return self._predict_node_oof(self.pipeline.root_node, {}, tuple(dict.fromkeys(output_modes)))

    def _predict_node_oof(self, node: PipelineNode,
                          node_outputs: Dict[PipelineNode, Dict[str, OutputData]],
                          output_modes: Sequence[str] = ('default',)) -> Dict[str, OutputData]:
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
                           node_outputs: Dict[PipelineNode, Dict[str, OutputData]],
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
                           node_outputs: Dict[PipelineNode, Dict[str, OutputData]],
                           transforms: Dict[PipelineNode, NodeFoldResult]) -> Tuple[InputData, InputData]:
        if not node.nodes_from:
            if node.direct_set:
                raise ValueError('OOF pipeline evaluation does not support directly assigned node data yet.')
            return (_split_input_data_by_indexes(self.input_data, split.train_ids),
                    _split_input_data_by_indexes(self.input_data, split.test_ids))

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
        return (self._merge_parent_outputs(parents, train_outputs),
                self._merge_parent_outputs(parents, test_outputs))

    @staticmethod
    def _merge_parent_outputs(parents: List[PipelineNode], outputs: List[OutputData]) -> InputData:
        merged = DataMerger.get(outputs).merge()
        merged.supplementary_data.previous_operations = [parent.operation.operation_type for parent in parents]
        return merged

    def _merge_fold_outputs(self, fold_outputs: List[Tuple[OOFSplit, OutputData]]) -> OutputData:
        positions = np.concatenate([split.test_ids for split, _ in fold_outputs])
        order = np.argsort(positions)
        outputs = [output for _, output in fold_outputs]
        first_output = outputs[0]
        return replace(
            first_output,
            idx=np.asarray(self.input_data.idx).copy(),
            features=self._concat_by_positions([output.features for output in outputs], order),
            predict=self._concat_by_positions([output.predict for output in outputs], order),
            target=self._concat_by_positions([output.target for output in outputs], order),
            categorical_features=self._concat_by_positions([output.categorical_features for output in outputs], order),
            task=deepcopy(first_output.task),
            supplementary_data=deepcopy(first_output.supplementary_data),
        )

    def _slice_output(self, output: OutputData, positions: np.ndarray) -> OutputData:
        return replace(output, idx=self._take_rows(output.idx, positions),
                       features=self._take_rows(output.features, positions),
                       predict=self._take_rows(output.predict, positions),
                       target=self._take_rows(output.target, positions),
                       categorical_features=self._take_rows(output.categorical_features, positions),
                       supplementary_data=deepcopy(output.supplementary_data))

    def _next_fit_id(self) -> int:
        fit_id = self._fit_id
        self._fit_id += 1
        return fit_id

    @staticmethod
    def _concat_by_positions(values: List[Optional[np.ndarray]], order: np.ndarray) -> Optional[np.ndarray]:
        if values[0] is None:
            return None
        return np.concatenate([np.asarray(value) for value in values], axis=0)[order]

    @staticmethod
    def _take_rows(data, positions: np.ndarray):
        if data is None:
            return None
        if hasattr(data, 'iloc'):
            return data.iloc[positions]
        return np.take(data, positions, axis=0)
