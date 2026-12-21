"""Device-local row algorithms and native stratified split contracts."""
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import torch

from fedot.core.data.merge.data_merger import TensorDataMerger
from fedot.core.caching.hasher import Hasher
from fedot.core.data.split.data_split import train_test_tensor_data_setup
from fedot.core.data.split.tensor_split import stratified_split_indices
from fedot.core.data.tensor_data.contracts import TensorDataContractError, select_rows
from fedot.core.data.tensor_data.row_operations import (
    align_row_labels, align_sampled_row_labels, row_label_codes, row_labels_equal, row_membership, row_positions,
    take_rows,
)
from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.data.tensor_data.tools import td_values_equal
from fedot.core.data.prepared_data.prepared_data import PreparedData
from fedot.preprocessing.tools.tools import update_tensor_data
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum


pytestmark = pytest.mark.unit


@pytest.fixture(params=['cpu', 'cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    return request.param


@contextmanager
def no_host_arrays(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('A tensor was moved through CPU/NumPy')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu', forbidden)
        patch.setattr(torch.Tensor, 'numpy', forbidden)
        patch.setattr(torch.Tensor, 'tolist', forbidden)
        yield


@pytest.mark.parametrize('target', [
    [0] * 50 + [1] * 30 + [2] * 20,
    [0] * 7 + [1] * 11 + [2] * 13,
    [[0, 1]] * 10 + [[1, 0]] * 10 + [[1, 1]] * 10,
])
def test_stratification_is_proportional_disjoint_and_reproducible(target, device, monkeypatch):
    target = torch.tensor(target, device=device)
    train_size = int(len(target) * .8)
    global_state = torch.random.get_rng_state().clone()
    with no_host_arrays(monkeypatch):
        first = stratified_split_indices(target, train_size, random_seed=17)
        repeated = stratified_split_indices(target, train_size, random_seed=17)
        different = stratified_split_indices(target, train_size, random_seed=18)
    train, test = first
    assert train.device == test.device == target.device
    assert len(train) == train_size and len(test) == len(target) - train_size
    assert torch.equal(torch.cat(first).sort().values, torch.arange(len(target), device=device))
    assert all(torch.equal(left, right) for left, right in zip(first, repeated))
    assert not torch.equal(train, different[0])
    assert torch.equal(torch.random.get_rng_state(), global_state)
    _, counts = torch.unique(target, dim=0, return_counts=True)
    _, actual = torch.unique(target[train], dim=0, return_counts=True)
    assert torch.all((actual - counts * train_size / len(target)).abs() < 1)


@pytest.mark.parametrize('target, train_size', [([0] * 9 + [1], 8), ([0, 0, 1, 1, 2, 2], 2)])
def test_unsupported_strata_keep_sequential_fallback(target, train_size, device, monkeypatch):
    target = torch.tensor(target, device=device)
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.arange(len(target), device=device).reshape(-1, 1).float(),
                      target=target, idx=torch.arange(len(target), device=device))
    with no_host_arrays(monkeypatch):
        assert stratified_split_indices(target, train_size) is None
        train, test = train_test_tensor_data_setup(data, train_size / len(target), stratify=True)
    assert torch.equal(train.idx, torch.arange(train_size, device=device))
    assert torch.equal(test.idx, torch.arange(train_size, len(target), device=device))


def test_tensor_selection_alignment_and_comparison_do_not_use_host_arrays(device, monkeypatch):
    labels = torch.tensor([9, 2, 7, 4], device=device)
    selected = torch.tensor([4, 9], device=device)
    values = torch.tensor([[90.], [20.], [70.], [40.]], device=device)
    with no_host_arrays(monkeypatch):
        positions = row_positions(labels, selected)
        result = take_rows(values, positions)
        aligned = align_row_labels([labels, torch.tensor([7, 9], device=device)], main=0)
        masked = select_rows(values, torch.tensor([True, False, True, False], device=device))
        equal = td_values_equal(values, values.clone())
    assert torch.equal(positions, torch.tensor([3, 0], device=device))
    assert torch.equal(result, torch.tensor([[40.], [90.]], device=device))
    assert torch.equal(aligned[0], torch.tensor([0, 2], device=device))
    assert torch.equal(aligned[1], torch.tensor([1, 0], device=device))
    assert torch.equal(masked, values[[0, 2]])
    assert equal


def test_identical_branch_labels_keep_all_rows_including_duplicates(device):
    labels = torch.tensor([5, 5, 3, 7], device=device)
    assert align_row_labels([labels], main=0) is None
    assert align_row_labels([labels, labels.clone()], main=1) is None


def test_alignment_follows_main_branch_order(device):
    main = torch.tensor([30, 10, 20], device=device)
    other = torch.tensor([20, 40, 30, 10], device=device)
    main_positions, other_positions = align_row_labels([main, other], main=0)
    assert torch.equal(main_positions, torch.tensor([0, 1, 2], device=device))
    assert torch.equal(other[other_positions], main)
    other_first = align_row_labels([main, other], main=1)
    assert torch.equal(main[other_first[0]], torch.tensor([20, 30, 10], device=device))


def test_duplicated_labels_are_paired_by_order_of_appearance(device):
    main = torch.tensor([5, 7, 5, 5], device=device)
    other = torch.tensor([5, 9, 5, 7], device=device)
    main_positions, other_positions = align_row_labels([main, other], main=0)
    assert main_positions.tolist() == [0, 1, 2]
    assert other_positions.tolist() == [0, 3, 2]


def test_sampled_alignment_expands_ordinary_branches_in_sample_order(device):
    copies = torch.tensor([0, 1, 2, 3], device=device)
    origins = torch.tensor([30, 30, 10, 20], device=device)
    ordinary = torch.tensor([20, 30, 10], device=device)
    sampled_positions, ordinary_positions = align_sampled_row_labels([copies, ordinary], [origins, None], 0)
    assert torch.equal(sampled_positions, copies)
    assert torch.equal(ordinary[ordinary_positions], origins)
    reordered = copies.flip(0)
    _, reordered_positions = align_sampled_row_labels([copies, reordered], [origins, origins.flip(0)], 0)
    assert torch.equal(reordered[reordered_positions], copies)


def test_sampled_alignment_drops_missing_originals_and_rejects_duplicated_labels(device):
    copies = torch.tensor([0, 1, 2], device=device)
    origins = torch.tensor([30, 30, 10], device=device)
    positions = align_sampled_row_labels([copies, torch.tensor([10, 20], device=device)], [origins, None], 0)
    assert torch.equal(positions[0], torch.tensor([2], device=device))
    assert torch.equal(positions[1], torch.tensor([0], device=device))
    with pytest.raises(ValueError, match='duplicated row labels'):
        align_sampled_row_labels([copies, torch.tensor([30, 30, 10], device=device)], [origins, None], 0)


def test_host_labels_are_factorized_jointly(device):
    codes = row_label_codes([np.array(['c', 'a', 'b']), ['b', 'c']], device)
    assert all(code.device == torch.device(device) for code in codes)
    assert codes[0][2] == codes[1][0] and codes[0][0] == codes[1][1]
    assert len(set(codes[0].tolist())) == 3
    numeric = row_label_codes([np.array([1, 2]), torch.tensor([2, 1], dtype=torch.int32, device=device)], device)
    assert numeric[0].dtype == numeric[1].dtype == torch.int64


def test_host_category_selection_and_mask_validation(device):
    categories = np.array([['red'], ['blue'], ['green']], dtype=object)
    selected = take_rows(categories, torch.tensor([2, 0], device=device))
    assert selected[:, 0].tolist() == ['green', 'red']
    assert take_rows(None, torch.tensor([], dtype=torch.long, device=device)) is None
    for mask in (torch.ones(3, dtype=torch.long, device=device), torch.ones(3, 1, dtype=torch.bool, device=device)):
        with pytest.raises(TensorDataContractError, match='one boolean per sample'):
            select_rows(torch.ones(3, 2, device=device), mask)


def test_row_origins_are_owned_sliced_validated_and_hashed(device, monkeypatch):
    origins = torch.tensor([40, 40, 10], device=device)
    source = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.tabular,
                        torch.arange(3., device=device).reshape(-1, 1), idx=torch.arange(3, device=device),
                        row_origin_idx=origins)
    origins.zero_()
    with no_host_arrays(monkeypatch):
        selected = source.subset_rows(torch.tensor([1, 2, 1], device=device))
        assert row_labels_equal(selected.row_origin_idx, torch.tensor([40, 10, 40], device=device))
        assert torch.equal(row_membership(selected.row_origin_idx, source.row_origin_idx, device=source.device),
                           torch.ones(3, dtype=torch.bool, device=device))
    assert Hasher.hash(source) != Hasher.hash(replace(source, row_origin_idx=source.row_origin_idx + 1))
    with pytest.raises(TensorDataContractError, match='row_origin_idx'):
        replace(source, row_origin_idx=source.row_origin_idx[:2])
    with pytest.raises(TensorDataContractError, match='idx'):
        replace(source, idx=None)
    source.to('cpu')
    assert source.row_origin_idx.device == source.features.device


def test_host_row_alignment_helpers():
    assert row_labels_equal(['b', 'a', 'b'], np.array(['b', 'a', 'b']))
    assert row_positions(['a', 'b', 'c'], ['b', 'b', 'a']).tolist() == [1, 1, 0]
    assert row_membership(['b', 'b', 'a'], ['a', 'c'], device='cpu').tolist() == [False, False, True]


def test_optional_row_removal_preserves_origin_mapping(device, monkeypatch):
    source = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.tabular,
                        torch.arange(3., device=device).reshape(-1, 1), idx=torch.arange(3, device=device),
                        row_origin_idx=torch.tensor([40, 40, 10], device=device))
    prepared = PreparedData(features=source.features[[2, 1]], target=None, idx_mapping={0: 0},
                            row_idx=source.idx[[2, 1]])
    with no_host_arrays(monkeypatch):
        updated = update_tensor_data(source, prepared).validate()
    torch.testing.assert_close(updated.row_origin_idx, torch.tensor([10, 40], device=device))


def test_tensor_subset_rows_repeats_all_row_fields_and_invalidates_fingerprint(device):
    values = torch.arange(6., device=device).reshape(3, 2)
    source = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular, values,
                        target=torch.tensor([0, 1, 0], device=device), idx=['a', 'b', 'c'],
                        predict=values[:, :1], categorical_features=np.array([['red'], ['blue'], ['green']]),
                        categorical_idx=[1], numerical_idx=[0], categorical_source_idx=[7],
                        idx_mapping={0: 5, 1: 7}, features_names=['value', 'color'], fingerprint='original')
    selected = source.subset_rows(torch.tensor([2, 0, 2], device=device))
    torch.testing.assert_close(selected.features, values[[2, 0, 2]])
    torch.testing.assert_close(selected.target, source.target[[2, 0, 2]])
    torch.testing.assert_close(selected.predict, source.predict[[2, 0, 2]])
    assert selected.idx == ['c', 'a', 'c']
    assert selected.categorical_features[:, 0].tolist() == ['green', 'red', 'green']
    assert selected.idx_mapping == source.idx_mapping
    assert selected.features_names == source.features_names
    assert selected.fingerprint is None
    assert source.fingerprint == 'original'
    selected.features.zero_()
    torch.testing.assert_close(source.features, torch.arange(6., device=device).reshape(3, 2))


@pytest.mark.parametrize('host_labels', [False, True])
def test_split_and_merge_align_tensor_rows_without_host_roundtrip(device, monkeypatch, host_labels):
    left = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.tensor([[90.], [20.], [70.]], device=device),
                      idx=torch.tensor([9, 2, 7], device=device), target=torch.tensor([1, 0, 1], device=device))
    right = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                       torch.tensor([[700.], [900.], [300.]], device=device),
                       idx=np.array([7, 9, 3]) if host_labels else torch.tensor([7, 9, 3], device=device))
    with no_host_arrays(monkeypatch):
        merged = TensorDataMerger([left, right], [False, False]).merge()
    assert torch.equal(merged.idx, torch.tensor([9, 7], device=device))
    assert torch.equal(merged.features, torch.tensor([[90., 900.], [70., 700.]], device=device))
    assert torch.equal(merged.target, torch.tensor([1, 1], device=device))


def test_stratified_tensordata_split_keeps_all_row_fields_on_device(device, monkeypatch):
    target = torch.arange(90, device=device) % 3
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                      torch.arange(90., device=device).reshape(-1, 1), target=target,
                      idx=torch.arange(90, device=device), predict=torch.arange(90., device=device))
    with no_host_arrays(monkeypatch):
        train, test = train_test_tensor_data_setup(data, stratify=True)
    for part in (train, test):
        assert part.device == data.device
        assert torch.equal(part.idx.float(), part.features[:, 0])
        assert torch.equal(part.predict, part.idx.float())
        assert torch.equal(part.target, target[part.idx])


def test_stratified_holdout_keeps_rare_class_in_both_parts(device):
    target = torch.tensor([0] * 98 + [1] * 2, device=device)
    train, test = stratified_split_indices(target, 80)
    assert len(train) == 80 and len(test) == 20
    assert set(target[train].tolist()) == set(target[test].tolist()) == {0, 1}
