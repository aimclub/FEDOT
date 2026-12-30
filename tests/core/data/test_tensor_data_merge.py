from dataclasses import replace

import numpy as np
import pytest
import torch

from fedot.core.data.merge.data_merger import TensorDataMerger
from fedot.core.data.merge import data_merger as merger_module
from fedot.core.data.tensor_data import row_operations
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.pipelines.node import PipelineNode
from fedot.core.operations.implementations.data_operations.resampling import ResampleImplementation
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.validation.errors import FedotValidationError


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('host_labels', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_merger_expands_predictions_by_row_origins_and_preserves_categories(device, host_labels, reverse):
    labels = ['a', 'b', 'c', 'd'] if host_labels else torch.tensor([10, 20, 30, 40], device=device)
    source = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                        torch.arange(8., device=device).reshape(4, 2), target=torch.tensor([0, 0, 0, 1], device=device),
                        idx=labels, categorical_features=np.array([['a'], ['b'], ['c'], ['d']]),
                        categorical_idx=[1], categorical_source_idx=[1], numerical_idx=[0], idx_mapping={0: 0, 1: 1})
    sampled = ResampleImplementation().transform_for_fit(source)
    prediction = replace(source, predict=source.features[:, 0] + 100)
    outputs = [prediction, sampled]
    roles = [True, False]
    if reverse:
        outputs.reverse()
        roles.reverse()
    merger = TensorDataMerger(outputs, roles, main_output_index=outputs.index(prediction))
    merged = merger.merge()
    positions = torch.tensor([3, 3, 3, 0, 1, 2], device=device)
    prediction_column = 2 if reverse else 0
    torch.testing.assert_close(merged.features[:, prediction_column], prediction.predict[positions])
    torch.testing.assert_close(merged.target, source.target[positions])
    torch.testing.assert_close(merged.idx, torch.arange(6, device=device))
    np.testing.assert_array_equal(merged.categorical_features[:, 0], np.array(['d', 'd', 'd', 'a', 'b', 'c']))
    expected_origins = ['d', 'd', 'd', 'a', 'b', 'c'] if host_labels else torch.tensor(
        [40, 40, 40, 10, 20, 30], device=device)
    if host_labels:
        assert merged.row_origin_idx == expected_origins
    else:
        torch.testing.assert_close(merged.row_origin_idx, expected_origins)
    aligned = merger.aligned_output(outputs.index(prediction))
    torch.testing.assert_close(aligned.predict, prediction.predict[positions])


def test_repeated_merges_keep_individual_copies_and_intersect_filtered_rows():
    source = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                        torch.arange(4.).reshape(-1, 1), idx=torch.tensor([10, 20, 30, 40]),
                        target=torch.tensor([0, 0, 0, 1]))
    sampled = ResampleImplementation().transform_for_fit(source)
    # Distinguish copies of the same original row to verify occurrence alignment.
    branch = replace(sampled, features=torch.arange(6.).reshape(-1, 1))
    reordered = branch.subset_rows(torch.tensor([5, 4, 3, 2, 1, 0]))
    joined = TensorDataMerger([sampled, reordered], [False, False]).merge()
    torch.testing.assert_close(joined.features[:, 1], torch.arange(6.))
    assert len(joined.features) == 6
    predictions = replace(source, predict=source.features[:, 0] + 100)
    rejoined = TensorDataMerger([predictions, joined], [True, False]).merge()
    assert len(rejoined.features) == 6
    torch.testing.assert_close(rejoined.row_origin_idx, sampled.row_origin_idx)
    # A subsequent branch drops original row 40; all its copies must disappear.
    filtered = source.subset_rows(torch.tensor([0, 1, 2]))
    reduced = TensorDataMerger([rejoined, filtered], [False, False]).merge()
    torch.testing.assert_close(reduced.idx, torch.tensor([3, 4, 5]))
    torch.testing.assert_close(reduced.row_origin_idx, source.idx[:3])


def test_merger_rejects_ambiguous_duplicated_labels_next_to_sampled_rows():
    source = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                        torch.arange(4.).reshape(-1, 1), idx=torch.tensor([10, 10, 30, 40]),
                        target=torch.tensor([0, 0, 0, 1]))
    sampled = ResampleImplementation().transform_for_fit(source)
    with pytest.raises(ValueError, match='duplicated row labels'):
        TensorDataMerger([replace(source, predict=source.features[:, 0]), sampled], [True, False]).merge()


def test_merger_rejects_conflicting_sampling_layouts():
    source = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.tabular,
                        torch.arange(3.).reshape(-1, 1), idx=torch.arange(3), row_origin_idx=torch.tensor([8, 8, 9]))
    conflicting = replace(source, row_origin_idx=torch.tensor([9, 8, 8]))
    with pytest.raises(ValueError, match='incompatible row origins'):
        TensorDataMerger([source, conflicting], [False, False]).merge()


@pytest.fixture
def classification_task():
    return Task(TaskTypesEnum.classification)


@pytest.fixture
def base_tensor_data(classification_task):
    return TensorData(
        task=classification_task,
        data_type=DataTypesEnum.tabular,
        idx=np.array([0, 1, 2, 3]),
        features=torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]),
        target=torch.tensor([[0.0], [1.0], [0.0], [1.0]]),
    )


@pytest.mark.unit
def test_tensor_data_merger_concatenates_parent_features(base_tensor_data):
    branch_a = replace(
        base_tensor_data, features=base_tensor_data.features[:, :1] * 10)
    branch_b = replace(
        base_tensor_data, features=base_tensor_data.features[:, 1:2] + 100)

    merged = TensorDataMerger([branch_a, branch_b]).merge()

    assert merged.features.shape == (4, 2)
    assert torch.allclose(merged.features[:, 0], branch_a.features[:, 0])
    assert torch.allclose(merged.features[:, 1], branch_b.features[:, 0])


def test_aligned_merger_does_not_reindex_fields(base_tensor_data, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Aligned fields must not be reindexed')

    monkeypatch.setattr(row_operations, 'row_positions', forbidden)
    monkeypatch.setattr(merger_module, 'take_rows', forbidden)
    merged = TensorDataMerger([base_tensor_data, base_tensor_data], [False, False]).merge()
    assert merged.target is base_tensor_data.target
    torch.testing.assert_close(merged.features, base_tensor_data.features.repeat(1, 2))


def test_merger_computes_one_alignment_for_all_fields(base_tensor_data, monkeypatch):
    reordered = base_tensor_data.subset_rows(torch.tensor([2, 0, 3, 1]))
    calls = []
    original = merger_module.align_row_labels

    def record(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(merger_module, 'align_row_labels', record)
    merger = TensorDataMerger([base_tensor_data, reordered], [False, False])
    merged = merger.merge()
    aligned = merger.aligned_output(1)
    assert len(calls) == 1
    torch.testing.assert_close(merged.features, base_tensor_data.features.repeat(1, 2))
    torch.testing.assert_close(aligned.features, base_tensor_data.features)
    torch.testing.assert_close(aligned.target, base_tensor_data.target)


@pytest.mark.unit
def test_tensor_data_merger_clears_predict_and_keeps_target(base_tensor_data):
    branch_a = replace(
        base_tensor_data,
        features=base_tensor_data.features[:, :1],
        predict=torch.tensor([0.1, 0.2, 0.3, 0.4]),
    )
    branch_b = replace(
        base_tensor_data,
        features=base_tensor_data.features[:, 1:2],
        predict=torch.tensor([0.5, 0.6, 0.7, 0.8]),
    )

    merged = TensorDataMerger([branch_a, branch_b]).merge()

    assert merged.predict is None
    assert torch.equal(merged.target, base_tensor_data.target)
    assert torch.allclose(merged.features[:, 0], branch_a.predict)
    assert torch.allclose(merged.features[:, 1], branch_b.predict)


@pytest.mark.unit
def test_tensor_data_merger_uses_branch_with_target_as_main(base_tensor_data):
    branch_without_target = replace(
        base_tensor_data,
        target=None,
        features=base_tensor_data.features[:, :1],
    )
    branch_with_target = replace(
        base_tensor_data,
        features=base_tensor_data.features[:, 1:2],
    )

    merged = TensorDataMerger(
        [branch_without_target, branch_with_target]).merge()

    assert torch.equal(merged.target, branch_with_target.target)
    assert merged.features.shape == (4, 2)


@pytest.mark.unit
def test_tensor_data_merger_filters_by_common_idx(base_tensor_data):
    branch_a = replace(
        base_tensor_data,
        idx=np.array([0, 1, 2, 3]),
        features=torch.tensor([[10.0], [20.0], [30.0], [40.0]]),
    )
    branch_b = replace(
        base_tensor_data,
        idx=np.array([1, 2, 3, 4]),
        features=torch.tensor([[101.0], [102.0], [103.0], [104.0]]),
    )

    merged = TensorDataMerger([branch_a, branch_b]).merge()

    assert np.array_equal(merged.idx, np.array([1, 2, 3]))
    assert merged.features.shape == (3, 2)
    assert torch.allclose(
        merged.features[:, 0], torch.tensor([20.0, 30.0, 40.0]))
    assert torch.allclose(
        merged.features[:, 1], torch.tensor([101.0, 102.0, 103.0]))
    assert torch.allclose(merged.target, torch.tensor([[1.0], [0.0], [1.0]]))


@pytest.mark.unit
def test_tensor_data_merger_single_model_parent_uses_prediction(base_tensor_data):
    branch = replace(
        base_tensor_data,
        features=base_tensor_data.features * 2,
        predict=torch.tensor([0.9, 0.8, 0.7, 0.6]),
    )

    merged = TensorDataMerger([branch]).merge()

    assert torch.equal(merged.features[:, 0], branch.predict)
    assert merged.predict is None


@pytest.mark.unit
def test_tensor_data_merger_raises_on_different_row_counts(base_tensor_data):
    branch_a = replace(base_tensor_data, idx=None, features=base_tensor_data.features[:2],
                       target=base_tensor_data.target[:2])
    branch_b = replace(base_tensor_data, idx=None, features=base_tensor_data.features[:3],
                       target=base_tensor_data.target[:3])

    with pytest.raises(ValueError, match='different row counts'):
        TensorDataMerger([branch_a, branch_b]).merge()


@pytest.mark.unit
def test_tensor_data_merger_raises_on_no_common_indices(base_tensor_data):
    branch_a = replace(base_tensor_data, idx=np.array([0, 1]),
                       features=base_tensor_data.features[:2], target=base_tensor_data.target[:2])
    branch_b = replace(base_tensor_data, idx=np.array([2, 3]),
                       features=base_tensor_data.features[2:], target=base_tensor_data.target[2:])

    with pytest.raises(ValueError, match='no common indices'):
        TensorDataMerger([branch_a, branch_b]).merge()


@pytest.mark.unit
def test_tensor_data_merger_raises_on_mixed_data_types(base_tensor_data):
    branch_a = replace(base_tensor_data, data_type=DataTypesEnum.tabular)
    branch_b = replace(base_tensor_data, data_type=DataTypesEnum.ts)

    with pytest.raises(FedotValidationError, match="Can't merge different TensorData data types"):
        TensorDataMerger([branch_a, branch_b]).merge()


@pytest.mark.unit
def test_tensor_data_merger_promotes_1d_features_to_2d(base_tensor_data):
    branch_a = replace(
        base_tensor_data,
        features=torch.tensor([10.0, 20.0, 30.0, 40.0]),
    )
    branch_b = replace(
        base_tensor_data,
        features=torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )

    merged = TensorDataMerger([branch_a, branch_b]).merge()

    assert merged.features.shape == (4, 2)
    assert torch.allclose(
        merged.features[:, 0], torch.tensor([10.0, 20.0, 30.0, 40.0]))
    assert torch.allclose(
        merged.features[:, 1], torch.tensor([1.0, 2.0, 3.0, 4.0]))


@pytest.mark.unit
def test_tensor_data_merger_flattens_branches_with_different_ndims(base_tensor_data):
    branch_2d = replace(
        base_tensor_data,
        features=torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]),
    )
    branch_3d = replace(
        base_tensor_data,
        features=torch.arange(24, dtype=torch.float32).reshape(4, 2, 3),
    )

    merged = TensorDataMerger([branch_2d, branch_3d]).merge()

    assert merged.features.shape == (4, 8)
    assert torch.allclose(merged.features[:, :2], branch_2d.features)
    assert torch.allclose(
        merged.features[:, 2:], branch_3d.features.reshape(4, -1))


@pytest.mark.unit
def test_tensor_data_merger_flattens_incompatible_same_ndim_shapes(base_tensor_data):
    branch_a = replace(
        base_tensor_data,
        features=torch.arange(24, dtype=torch.float32).reshape(4, 2, 3),
    )
    branch_b = replace(
        base_tensor_data,
        features=torch.arange(12, dtype=torch.float32).reshape(4, 1, 3),
    )

    merged = TensorDataMerger([branch_a, branch_b]).merge()

    assert merged.features.shape == (4, 9)
    assert torch.allclose(
        merged.features[:, :6], branch_a.features.reshape(4, -1))
    assert torch.allclose(
        merged.features[:, 6:], branch_b.features.reshape(4, -1))


@pytest.mark.unit
def test_tensordata_from_parents_merges_stub_parent_outputs(base_tensor_data):
    parent_a = PipelineNode('scaling')
    parent_b = PipelineNode('normalization')

    parent_a.fit = lambda tensor_data, predictions_cache=None, fold_id=None: replace(
        tensor_data,
        features=tensor_data.features[:, :1] * 10,
        predict=torch.full((tensor_data.features.shape[0],), 999.0),
    )
    parent_b.fit = lambda tensor_data, predictions_cache=None, fold_id=None: replace(
        tensor_data,
        features=tensor_data.features[:, 1:2] + 100,
        predict=torch.full((tensor_data.features.shape[0],), 888.0),
    )

    child = PipelineNode('torch_linear', nodes_from=[parent_b, parent_a])
    merged = child._tensordata_from_parents(
        base_tensor_data, parent_operation='fit')

    ordered_parents = [
        node.operation.operation_type for node in child._nodes_from_with_fixed_order()]
    assert ordered_parents == ['normalization', 'scaling']
    assert merged.features.shape == (4, 2)
    assert merged.predict is None
    assert torch.allclose(
        merged.features[:, 0], base_tensor_data.features[:, 1] + 100)
    assert torch.allclose(
        merged.features[:, 1], base_tensor_data.features[:, 0] * 10)


@pytest.mark.unit
def test_tensor_data_merger_keeps_duplicated_labels_of_one_parent(base_tensor_data):
    branch = replace(base_tensor_data, idx=torch.tensor([5, 5, 7, 7]))

    merged = TensorDataMerger([branch], [False]).merge()

    assert merged.idx.tolist() == [5, 5, 7, 7]
    assert torch.equal(merged.features, branch.features)
    assert torch.equal(merged.target, branch.target)


@pytest.mark.unit
def test_tensor_data_merger_keeps_duplicated_labels_of_parents_with_same_rows(base_tensor_data):
    labels = np.array(['a', 'a', 'b', 'b'], dtype=object)
    branch_a = replace(base_tensor_data, idx=labels, features=base_tensor_data.features[:, :1])
    branch_b = replace(base_tensor_data, idx=labels.copy(), features=base_tensor_data.features[:, 1:])

    merged = TensorDataMerger([branch_a, branch_b], [False, False]).merge()

    assert list(merged.idx) == list(labels)
    assert torch.equal(merged.features, base_tensor_data.features)


@pytest.mark.unit
def test_tensor_data_merger_pairs_duplicated_labels_of_parents_with_different_rows(base_tensor_data):
    branch_a = replace(base_tensor_data, idx=np.array([5, 7, 5, 8]), features=base_tensor_data.features[:, :1])
    branch_b = replace(base_tensor_data, idx=np.array([9, 5, 5, 7]), features=base_tensor_data.features[:, 1:])

    merged = TensorDataMerger([branch_a, branch_b], [False, False]).merge()

    assert merged.idx.tolist() == [5, 7, 5]
    assert torch.equal(merged.features[:, 0], branch_a.features[[0, 1, 2], 0])
    assert torch.equal(merged.features[:, 1], branch_b.features[[1, 3, 2], 0])


@pytest.mark.unit
def test_tensor_data_merger_preserves_main_row_order(base_tensor_data):
    branch_a = replace(base_tensor_data, idx=torch.tensor([3, 0, 2, 1]))
    branch_b = replace(base_tensor_data, target=None, idx=torch.tensor([1, 2, 3, 0]),
                       features=torch.tensor([[10.], [20.], [30.], [0.]]))

    merged = TensorDataMerger([branch_b, branch_a], [False, False]).merge()

    assert merged.idx.tolist() == [3, 0, 2, 1]
    assert torch.equal(merged.target, base_tensor_data.target)
    assert merged.features[:, 0].tolist() == [30., 0., 20., 10.]
    assert torch.equal(merged.features[:, 1:], base_tensor_data.features)


@pytest.mark.unit
def test_tensor_data_merger_casts_branches_to_main_dtype(base_tensor_data):
    branch_a = replace(base_tensor_data, features=base_tensor_data.features[:, :1].float())
    branch_b = replace(base_tensor_data, target=None, features=base_tensor_data.features[:, 1:].double())

    merged = TensorDataMerger([branch_b, branch_a], [False, False]).merge()

    assert merged.features.dtype == torch.float32
    assert torch.equal(merged.features, base_tensor_data.features[:, [1, 0]].float())


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
def test_tensor_data_merger_moves_branches_to_main_device(base_tensor_data):
    main = replace(base_tensor_data, idx=torch.arange(4, device='cuda'),
                   features=base_tensor_data.features.cuda(), target=base_tensor_data.target.cuda())
    other = replace(base_tensor_data, target=None, idx=torch.tensor([3, 2, 1, 0]),
                    features=base_tensor_data.features[[3, 2, 1, 0], :1])

    merged = TensorDataMerger([main, other], [False, False]).merge()

    assert merged.features.device == main.device
    assert torch.equal(merged.features[:, 2].cpu(), base_tensor_data.features[:, 0])
