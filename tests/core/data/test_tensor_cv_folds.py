import pytest
import torch
from sklearn.model_selection import KFold

from fedot.core.data.split.cv_folds import tensor_cv_indices
from fedot.core.data.tensor_data import TensorData
from fedot.core.repository.tasks import Task, TaskTypesEnum


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))]


def make_data(device, task=TaskTypesEnum.classification):
    target = torch.tensor([7] * 6 + [-3] * 7 + [100] * 10, device=device)
    return TensorData(Task(task), 'tabular', torch.arange(46., device=device).reshape(23, 2),
                      target=target, idx=torch.arange(23, device=device) + 100)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('stratify', [False, True])
def test_tensor_folds_partition_rows_without_advancing_global_rng(device, stratify):
    data = make_data(device)
    before = torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state()

    folds = tensor_cv_indices(data, 5, shuffle=True, stratify=stratify, random_seed=19)
    repeated = tensor_cv_indices(data, 5, shuffle=True, stratify=stratify, random_seed=19)
    changed = tensor_cv_indices(data, 5, shuffle=True, stratify=stratify, random_seed=20)

    after = torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state()
    torch.testing.assert_close(before, after)
    assert sorted(len(test) for _, test in folds) == [4, 4, 5, 5, 5]
    all_test = torch.cat([test for _, test in folds])
    torch.testing.assert_close(all_test.sort().values, torch.arange(23, device=device))
    for (train, test), (again_train, again_test) in zip(folds, repeated):
        assert train.device == test.device == data.device
        assert not torch.isin(train, test).any()
        torch.testing.assert_close(torch.cat((train, test)).sort().values, torch.arange(23, device=device))
        torch.testing.assert_close(train, again_train)
        torch.testing.assert_close(test, again_test)
        if stratify:
            torch.testing.assert_close(data.target[train].unique(), data.target.unique())
    if stratify:
        for label in data.target.unique():
            counts = torch.stack([(data.target[test] == label).sum() for _, test in folds])
            assert counts.max() - counts.min() <= 1
    assert any(not torch.equal(a[1], b[1]) for a, b in zip(folds, changed))


@pytest.mark.parametrize('stratify', [False, True])
def test_sequential_regression_folds_match_sklearn_positions(stratify):
    data = make_data('cpu', TaskTypesEnum.regression)
    for (train, test), (expected_train, expected_test) in zip(
            tensor_cv_indices(data, 5, stratify=stratify), KFold(5).split(range(23))):
        torch.testing.assert_close(train, torch.as_tensor(expected_train))
        torch.testing.assert_close(test, torch.as_tensor(expected_test))


@pytest.mark.parametrize('device', DEVICES)
def test_cv_does_not_convert_targets_or_indices_to_numpy(device, monkeypatch):
    data = make_data(device)

    def forbidden(*args, **kwargs):
        raise AssertionError('CV indices must stay in Torch')

    monkeypatch.setattr(torch.Tensor, 'cpu', forbidden)
    monkeypatch.setattr(torch.Tensor, 'numpy', forbidden)
    assert len(tensor_cv_indices(data, 3, shuffle=True)) == 3


@pytest.mark.parametrize('folds', [True, 1, 24, 2.5])
def test_invalid_fold_counts_are_rejected(folds):
    with pytest.raises(ValueError, match='cv_folds'):
        tensor_cv_indices(make_data('cpu'), folds)


def test_singleton_strata_are_rejected_without_falling_back_to_random_split():
    data = make_data('cpu')
    data.target[0] = 900
    with pytest.raises(ValueError, match='singletons'):
        tensor_cv_indices(data, 3)


def test_rare_classes_can_have_fewer_rows_than_folds():
    data = make_data('cpu')
    data.target = torch.tensor([0] * 2 + [1] * 21)
    for train, _ in tensor_cv_indices(data, 5, shuffle=True):
        torch.testing.assert_close(data.target[train].unique(), torch.tensor([0, 1]))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('target, folds', [([0] * 4 + [1] * 4, 2),
                                           ([0] * 6 + [1] * 2, 4),
                                           ([0] * 5 + [1], 3)])
def test_non_stratified_classification_rejects_loss_of_training_classes(device, target, folds, monkeypatch):
    target = torch.tensor(target, device=device)
    data = TensorData(Task(TaskTypesEnum.classification), 'tabular',
                      torch.arange(len(target), device=device).float().reshape(-1, 1), target=target)

    def forbidden(*args, **kwargs):
        raise AssertionError('Class coverage checks must stay in Torch')

    monkeypatch.setattr(torch.Tensor, 'cpu', forbidden)
    monkeypatch.setattr(torch.Tensor, 'numpy', forbidden)
    with pytest.raises(ValueError, match='enable stratify=True'):
        tensor_cv_indices(data, folds, stratify=False)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('multioutput', [False, True])
def test_valid_non_stratified_classification_preserves_the_requested_split(device, multioutput):
    target = torch.arange(8, device=device) % 2
    if multioutput:
        target = torch.stack((target, 1 - target), dim=1)
    data = TensorData(Task(TaskTypesEnum.classification), 'tabular',
                      torch.arange(8., device=device).reshape(-1, 1), target=target)
    for (train, test), (expected_train, expected_test) in zip(
            tensor_cv_indices(data, 2, stratify=False), KFold(2).split(range(8))):
        torch.testing.assert_close(train, torch.as_tensor(expected_train, device=device))
        torch.testing.assert_close(test, torch.as_tensor(expected_test, device=device))


def test_stratified_folds_are_reduced_to_the_rarest_class_size():
    """A class with three rows cannot be in every validation fold of five; three folds keep it there."""
    target = torch.tensor([0] * 10 + [1] * 10 + [2] * 3)
    data = TensorData(Task(TaskTypesEnum.classification), 'tabular', torch.arange(46.).reshape(23, 2),
                      target=target)

    folds = tensor_cv_indices(data, 5, shuffle=True, stratify=True)

    assert len(folds) == 3
    for _, test in folds:
        assert set(target[test].tolist()) == {0, 1, 2}
    assert len(tensor_cv_indices(data, 5, shuffle=True, stratify=False)) == 5
