import pytest
import torch

from fedot.core.data.split.validation_split import train_validation_indices


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))]


@pytest.mark.unit
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('counts,fraction,validation_count', [
    ([60, 30, 10], 0.2, 20),
    ([9, 1], 0.1, 1),
    ([1, 1, 98], 0.2, 20),
    ([2, 2, 96], 0.97, 97),
    ([1, 1, 1], 0.34, 0),
    ([2, 2], 0.75, 0),
    ([5, 5], 0, 0),
    ([1], 0.5, 0),
    ([1, 1], 0.5, 0),
])
def test_stratified_validation_preserves_training_classes(device, counts, fraction, validation_count):
    labels = torch.arange(len(counts), device=device) * 7 - 5
    target = torch.repeat_interleave(labels, torch.tensor(counts, device=device))
    before = target.clone()

    train, validation = train_validation_indices(target, fraction, stratify=True)

    assert train.device == validation.device == target.device
    assert train.dtype == validation.dtype == torch.long
    assert len(validation) == validation_count
    assert len(train) + len(validation) == len(target)
    torch.testing.assert_close(torch.sort(torch.cat((train, validation))).values,
                               torch.arange(len(target), device=device))
    torch.testing.assert_close(torch.unique(target[train]), labels)
    torch.testing.assert_close(target, before)
    if counts == [2, 2, 96]:
        assert torch.equal(torch.bincount((target[train] + 5) // 7), torch.ones(3, device=device, dtype=torch.long))
    if counts == [60, 30, 10]:
        assert torch.equal(torch.bincount((target[train] + 5) // 7), torch.tensor([48, 24, 8], device=device))


@pytest.mark.unit
@pytest.mark.parametrize('device', DEVICES)
def test_split_is_reproducible_without_advancing_global_rng(device):
    target = torch.arange(100, device=device) % 3
    rng_before = torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state()

    first = train_validation_indices(target, 0.2, stratify=True, random_seed=23)
    repeated = train_validation_indices(target, 0.2, stratify=True, random_seed=23)
    changed = train_validation_indices(target, 0.2, stratify=True, random_seed=24)

    rng_after = torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state()
    torch.testing.assert_close(rng_after, rng_before)
    for actual, expected in zip(first, repeated):
        torch.testing.assert_close(actual, expected)
    assert not torch.equal(first[0], changed[0])


@pytest.mark.unit
def test_unstratified_split_keeps_previous_cpu_permutation():
    target = torch.linspace(-1, 1, 20)
    indices = torch.randperm(20, generator=torch.Generator().manual_seed(23))

    train, validation = train_validation_indices(target, 0.2, random_seed=23)

    torch.testing.assert_close(train, indices[4:])
    torch.testing.assert_close(validation, indices[:4])


@pytest.mark.unit
def test_target_columns_use_joint_classes():
    target = torch.tensor([[0, 0], [0, 0], [0, 1], [1, 0], [1, 0]])

    train, validation = train_validation_indices(target, 0.4, stratify=True)

    assert len(validation) == 2
    torch.testing.assert_close(torch.unique(target[train], dim=0), torch.unique(target, dim=0))
    flat = target[:, 0]
    column = flat[:, None]
    for actual, expected in zip(train_validation_indices(flat, 0.4, stratify=True),
                                train_validation_indices(column, 0.4, stratify=True)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.unit
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('stratify', [False, True])
@pytest.mark.parametrize('string_origins', [False, True])
def test_copies_stay_together_in_internal_validation(device, stratify, string_origins, monkeypatch):
    origins = torch.repeat_interleave(torch.arange(9, device=device),
                                      torch.tensor([1, 3, 2, 1, 1, 2, 4, 1, 5], device=device))
    target = torch.tensor([0] * 4 + [1] * 4 + [2], device=device)[origins]
    labels = [f'row-{int(value)}' for value in origins] if string_origins else origins

    def forbidden(*args, **kwargs):
        raise AssertionError('Tensor data must stay on its device')

    monkeypatch.setattr(torch.Tensor, 'cpu', forbidden)
    monkeypatch.setattr(torch.Tensor, 'numpy', forbidden)
    train, validation = train_validation_indices(target, 0.4, stratify=stratify, row_origin_idx=labels)
    repeated = train_validation_indices(target, 0.4, stratify=stratify, row_origin_idx=labels)

    assert train.device == validation.device == target.device
    assert len(torch.unique(origins[validation])) == 4
    assert not torch.isin(origins[train], origins[validation]).any()
    torch.testing.assert_close(torch.sort(torch.cat((train, validation))).values,
                               torch.arange(len(target), device=device))
    for actual, expected in zip((train, validation), repeated):
        torch.testing.assert_close(actual, expected)
    if stratify:
        torch.testing.assert_close(torch.unique(target[train]), torch.arange(3, device=device))
        assert not (target[validation] == 2).any()


@pytest.mark.unit
@pytest.mark.parametrize('group_count', [1, 2])
def test_too_few_original_objects_disable_internal_validation(group_count):
    origins = torch.arange(group_count).repeat_interleave(5)
    train, validation = train_validation_indices(origins, 0.4, stratify=True, row_origin_idx=origins)
    torch.testing.assert_close(train, torch.arange(len(origins)))
    assert not len(validation)


@pytest.mark.unit
def test_unique_origins_preserve_the_standard_split():
    target = torch.arange(20) % 2
    for actual, expected in zip(train_validation_indices(target, 0.2, stratify=True),
                                train_validation_indices(target, 0.2, stratify=True,
                                                         row_origin_idx=torch.arange(20) + 10)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.unit
@pytest.mark.parametrize('fraction', [-0.1, 1, 1.1])
def test_invalid_validation_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match='validation_fraction'):
        train_validation_indices(torch.arange(10), fraction)
