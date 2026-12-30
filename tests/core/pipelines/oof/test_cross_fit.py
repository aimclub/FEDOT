from copy import deepcopy
from datetime import timedelta
from dataclasses import replace

import numpy as np
import pytest
import torch

from fedot.core.data.tensor_data import TensorData
from fedot.core.data.tensor_data.row_operations import row_labels_equal, row_positions
from fedot.core.operations.model import Model
from fedot.core.operations.data_operation import DataOperation
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.oof.execution import CrossFitResult, PipelineOOFExecutor
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.verification import verify_pipeline
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from fedot.validation.errors import FedotValidationError


@pytest.mark.parametrize('time_constraint', [None, timedelta(seconds=10)])
def test_pipeline_cross_fit_returns_aligned_modes_without_publishing_fold_models(time_constraint, monkeypatch):
    features = torch.randn(30, 3, generator=torch.Generator().manual_seed(42))
    features[:, 2] = torch.arange(30) % 3
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.table, features,
                      idx=np.arange(30) + 100, target=torch.arange(30) % 2,
                      categorical_idx=[2], numerical_idx=[0, 1], idx_mapping={0: 0, 1: 1, 2: 2},
                      categorical_source_idx=[2],
                      categorical_features=np.array([f'c{i % 3}' for i in range(30)], dtype=object)[:, None],
                      fingerprint='source')
    before = deepcopy(data)
    pipeline = Pipeline(PipelineNode('logit', nodes_from=[PipelineNode('logit')]))
    calls = []
    original_fit = Model.fit

    def fit(self, **kwargs):
        calls.append(kwargs['descriptive_id'])
        return original_fit(self, **kwargs)

    monkeypatch.setattr(Model, 'fit', fit)
    result = pipeline.cross_fit(data, cv_folds=3, output_modes=('labels', 'full_probs'),
                                time_constraint=time_constraint)

    assert isinstance(result, CrossFitResult)
    assert len(calls) == 6
    torch.testing.assert_close(result.predictions['labels'].predict.long(),
                               result.predictions['full_probs'].predict.argmax(dim=1))
    assert result.predictions['labels'].predict.shape == (30,)
    assert result.predictions['full_probs'].predict.shape == (30, 2)
    assert all(np.array_equal(output.idx, data.idx) for output in result.predictions.values())
    for output in result.predictions.values():
        np.testing.assert_array_equal(output.categorical_features, data.categorical_features)
        assert output.categorical_idx == data.categorical_idx
        assert output.idx_mapping == data.idx_mapping
        assert output.fingerprint is None
    assert data.fingerprint == 'source'
    assert torch.equal(result.reference.target, data.target)
    assert torch.equal(data.features, before.features)
    assert torch.equal(data.target, before.target)
    assert not pipeline.is_fitted
    assert all(node.fitted_operation is None for node in pipeline.nodes)
    with pytest.raises(FedotValidationError, match='not fitted'):
        pipeline.predict(data)


def test_cross_fit_preserves_existing_inference_state():
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table,
                      torch.arange(24, dtype=torch.float64).reshape(12, 2),
                      target=torch.arange(12, dtype=torch.float64), idx=np.arange(12))
    pipeline = Pipeline(PipelineNode('ridge'))
    fitted = object()
    pipeline.root_node.fitted_operation = fitted

    result = pipeline.cross_fit(data, cv_folds=3)

    assert result.predictions['default'].predict.shape[0] == 12
    assert pipeline.root_node.fitted_operation is fitted
    pipeline.unfit()
    assert not pipeline.is_fitted


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('labels', ['integer', 'fractional', 'string'])
def test_oof_places_reordered_fold_predictions_by_identity_at_every_level(device, labels, monkeypatch):
    count = 30
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(count, 3, generator=generator).to(device)
    ids = torch.randperm(count, generator=generator) + 100
    if labels == 'string':
        ids = np.array([f'row_{value}' for value in ids.tolist()])
    else:
        ids = ids.to(device) if labels == 'integer' else ids.to(device, torch.float64) / 4 + .125
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular, features,
                      idx=ids, target=torch.arange(count, device=device) % 3)
    first = PipelineNode('torch_linear', nodes_from=[PipelineNode('scaling'), PipelineNode('poly_features')])
    root = PipelineNode('torch_linear', nodes_from=[first])
    for node in (first, root):
        node.parameters = {'epochs': 2, 'validation_fraction': 0, 'random_state': 23}
    captured = {}
    original_fit, original_predict = Model.fit, Model.predict

    def record_fit(self, **kwargs):
        if kwargs['descriptive_id'] == root.descriptive_id:
            positions = row_positions(data.idx, kwargs['data'].idx).to(device)
            expected = captured[(first.descriptive_id, 'default')].index_select(0, positions)
            torch.testing.assert_close(kwargs['data'].features, expected)
        return original_fit(self, **kwargs)

    def reordered_predict(self, **kwargs):
        output = original_predict(self, **kwargs)
        key = (kwargs['descriptive_id'], kwargs.get('output_mode', 'default'))
        if key not in captured:
            captured[key] = output.predict.new_empty((count, *output.predict.shape[1:]))
        positions = row_positions(data.idx, output.idx).to(device)
        captured[key].index_copy_(0, positions, output.predict)
        # Also reorder at the root, so passing this test cannot depend on the
        # merger's particular sorting policy or on an identity fast path.
        return output.subset_rows(torch.arange(len(output.features) - 1, -1, -1, device=device))

    def forbidden(*args, **kwargs):
        raise AssertionError('Numerical row alignment must stay in Torch')

    monkeypatch.setattr(Model, 'fit', record_fit)
    monkeypatch.setattr(Model, 'predict', reordered_predict)
    if labels != 'string':
        monkeypatch.setattr(torch.Tensor, 'cpu', forbidden)
        monkeypatch.setattr(torch.Tensor, 'numpy', forbidden)
    result = Pipeline(root).cross_fit(data, cv_folds=3, output_modes=('labels', 'full_probs'))
    for mode, output in result.predictions.items():
        torch.testing.assert_close(output.predict, captured[(root.descriptive_id, mode)])
        torch.testing.assert_close(output.target, data.target)
        assert row_labels_equal(output.idx, data.idx)


@pytest.mark.parametrize('invalid', ['removed', 'duplicate', 'foreign', 'missing-labels', None])
def test_oof_fold_assembly_requires_the_original_validation_rows(invalid):
    source = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular,
                        torch.arange(24.).reshape(12, 2), target=torch.arange(12) % 2,
                        predict=torch.arange(12.), idx=None if invalid is None else torch.arange(12) + 100)
    executor = PipelineOOFExecutor(Pipeline(PipelineNode('torch_linear')), source, cv_folds=3)
    splits = next(iter(executor._splits.values()))
    outputs = [(split, source.subset_rows(split.test_ids)) for split in splits]
    split, first = outputs[0]
    if invalid == 'removed':
        first = first.subset_rows(torch.arange(len(first.features) - 1))
    elif invalid == 'duplicate':
        first = first.subset_rows(torch.tensor([0, 0, 2, 3]))
    elif invalid == 'foreign':
        first = replace(first, idx=first.idx + 1000)
    elif invalid == 'missing-labels':
        first = replace(first, idx=None)
    outputs[0] = split, first
    if invalid is not None:
        with pytest.raises(ValueError, match='validation row identities'):
            executor._merge_fold_outputs(outputs)
    else:
        result = executor._merge_fold_outputs(outputs)
        torch.testing.assert_close(result.predict, source.predict)
        torch.testing.assert_close(result.target, source.target)
        assert result.idx is None


@pytest.mark.parametrize('classes', [0, 2, 3], ids=['regression', 'binary', 'multiclass'])
@pytest.mark.parametrize('merge_main_branch', [False, True], ids=['residual-root', 'main-root'])
def test_oof_decompose_preserves_branch_targets_for_downstream_training(classes, merge_main_branch, monkeypatch):
    features = torch.randn(36, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    target = torch.arange(36) % classes * 5 + 2 if classes else features[:, 0].square() + 100
    task = Task(TaskTypesEnum.classification if classes else TaskTypesEnum.regression)
    data = TensorData(task, DataTypesEnum.tabular, features, target=target, idx=torch.arange(36) * 3 + 100)
    primary = PipelineNode('scaling')
    baseline = PipelineNode('logit' if classes else 'ridge', nodes_from=[primary])
    residual = PipelineNode('class_decompose' if classes else 'decompose', nodes_from=[primary, baseline])
    correction = PipelineNode('linear', nodes_from=[residual])
    root = PipelineNode('logit' if classes and merge_main_branch else 'ridge',
                        nodes_from=[correction, baseline] if merge_main_branch else [correction])
    baseline_predictions = {}
    observed_fits = {correction.descriptive_id: 0, root.descriptive_id: 0}
    original_fit, original_predict = Model.fit, Model.predict

    def residual_target(rows):
        prediction = torch.stack([baseline_predictions[row] for row in rows.tolist()]).reshape(len(rows), -1)
        labels = target[(rows - 100) // 3].reshape(len(rows), -1)
        if classes == 2:
            labels = labels == 7
        elif classes > 2:
            labels = labels == torch.unique(target)
        return labels.to(prediction.dtype) - prediction

    def record_fit(self, **kwargs):
        node_id = kwargs['descriptive_id']
        if node_id in observed_fits:
            fold_data = kwargs['data']
            expected = (target[(fold_data.idx - 100) // 3].reshape(-1, 1)
                        if node_id == root.descriptive_id and merge_main_branch else residual_target(fold_data.idx))
            torch.testing.assert_close(fold_data.target.reshape(len(fold_data.features), -1), expected)
            assert fold_data.task.task_type == (task.task_type if node_id == root.descriptive_id and merge_main_branch
                                                else TaskTypesEnum.regression)
            observed_fits[node_id] += 1
        return original_fit(self, **kwargs)

    def record_predict(self, **kwargs):
        output = original_predict(self, **kwargs)
        if kwargs['descriptive_id'] == baseline.descriptive_id:
            baseline_predictions.update(zip(output.idx.tolist(), output.predict))
        return output

    monkeypatch.setattr(Model, 'fit', record_fit)
    monkeypatch.setattr(Model, 'predict', record_predict)
    result = Pipeline(root).cross_fit(data, cv_folds=3)

    assert list(observed_fits.values()) == [3, 3]
    expected = target.reshape(-1, 1) if merge_main_branch else residual_target(data.idx)
    torch.testing.assert_close(result.predictions['default'].target.reshape(len(target), -1), expected)
    torch.testing.assert_close(result.reference.target, target)
    assert data.target is target


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('balance', ['expand_minority', 'reduce_majority'])
@pytest.mark.parametrize('layout', ['direct', 'repeated-merge', 'nested-models', 'models-only'])
def test_resampled_branches_align_inside_each_fold_without_changing_oof_population(
        device, balance, layout, monkeypatch):
    features = torch.randn(30, 3, generator=torch.Generator().manual_seed(7)).to(device)
    target = torch.tensor([0] * 24 + [1] * 6, device=device)
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular, features,
                      target=target, idx=torch.arange(30, device=device) + 100)
    sampling = PipelineNode('resample')
    sampling.parameters = {'balance': balance}
    baseline = PipelineNode('torch_linear', nodes_from=[sampling])
    learners = [baseline]
    parents = [baseline]
    if layout != 'models-only':
        scaling = PipelineNode('scaling', nodes_from=[sampling])
        parents.append(scaling)
        if layout == 'repeated-merge':
            first_join = PipelineNode('poly_features', nodes_from=parents)
            projection = PipelineNode('pca', nodes_from=[sampling])
            projection.parameters = {'n_components': 2}
            parents = [PipelineNode('normalization', nodes_from=[first_join, projection])]
        elif layout == 'nested-models':
            first_join = PipelineNode('normalization', nodes_from=parents)
            middle = PipelineNode('torch_linear', nodes_from=[first_join])
            parallel = PipelineNode('torch_linear', nodes_from=[scaling])
            raw_branch = PipelineNode('poly_features', nodes_from=[sampling])
            parents = [middle, parallel, raw_branch]
            learners.extend([middle, parallel])
    root = PipelineNode('torch_linear', nodes_from=parents)
    for node in [*learners, root]:
        node.parameters = {'epochs': 2, 'validation_fraction': 0, 'random_state': 23}
    pipeline = Pipeline(root)
    assert verify_pipeline(pipeline, task_type=TaskTypesEnum.classification)
    observed = {'root': 0, 'sampling': 0}
    original_model_fit, original_predict, original_operation_fit = Model.fit, Model.predict, DataOperation.fit

    def model_fit(self, **kwargs):
        fold_data = kwargs['data']
        if kwargs['descriptive_id'] == root.descriptive_id:
            observed['root'] += 1
            if layout == 'models-only':
                assert fold_data.row_origin_idx is None
                assert len(fold_data.features) == 20
            else:
                assert len(fold_data.features) == (32 if balance == 'expand_minority' else 8)
                torch.testing.assert_close(fold_data.target, target[fold_data.row_origin_idx - 100])
                counts = torch.unique(fold_data.target, return_counts=True)[1]
                assert bool((counts == counts[0]).all())
        return original_model_fit(self, **kwargs)

    def predict(self, **kwargs):
        output = original_predict(self, **kwargs)
        assert len(output.features) == 10
        assert output.row_origin_idx is None
        return output

    def operation_fit(self, **kwargs):
        if self.operation_type == 'resample':
            observed['sampling'] += 1
        return original_operation_fit(self, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('Native OOF must not convert numerical tensors to CPU/NumPy')

    with monkeypatch.context() as patch:
        patch.setattr(Model, 'fit', model_fit)
        patch.setattr(Model, 'predict', predict)
        patch.setattr(DataOperation, 'fit', operation_fit)
        patch.setattr(torch.Tensor, 'cpu', forbidden)
        patch.setattr(torch.Tensor, 'numpy', forbidden)
        result = pipeline.cross_fit(data, cv_folds=3)
    expected_sampling = {'models-only': 3, 'nested-models': 12}.get(layout, 6)
    assert observed == {'root': 3, 'sampling': expected_sampling}
    output = result.predictions['default']
    assert len(output.predict) == 30
    assert output.row_origin_idx is None
    torch.testing.assert_close(output.idx, data.idx)
    torch.testing.assert_close(output.target, target)
    assert data.row_origin_idx is None
    # Ordinary fit retains the sampled population through model boundaries.
    # OOF deliberately starts each model from the original held-out row population.
    training = pipeline.fit(data)
    assert len(training.features) == (48 if balance == 'expand_minority' else 12)
    torch.testing.assert_close(training.target, target[training.row_origin_idx - 100])
    inference = pipeline.predict(data)
    assert len(inference.predict) == 30
    assert inference.row_origin_idx is None


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))])
def test_native_oof_stays_in_torch_and_preserves_input_order(device, monkeypatch):
    features = torch.arange(72, device=device, dtype=torch.float32).reshape(24, 3) / 10
    data = TensorData(Task(TaskTypesEnum.classification), DataTypesEnum.tabular, features,
                      target=torch.arange(24, device=device) % 2, idx=torch.arange(24, device=device).flip(0) + 100)
    projection = PipelineNode('scaling')
    parent = PipelineNode('torch_linear', nodes_from=[projection])
    root = PipelineNode('torch_linear', nodes_from=[parent])
    for node in (parent, root):
        node.parameters = {'epochs': 2, 'validation_fraction': 0, 'random_state': 23}

    def forbidden(*args, **kwargs):
        raise AssertionError('The native OOF data path must not convert tensors to CPU/NumPy')

    monkeypatch.setattr(torch.Tensor, 'cpu', forbidden)
    monkeypatch.setattr(torch.Tensor, 'numpy', forbidden)
    result = Pipeline(root).cross_fit(data, 3, output_modes=('labels', 'full_probs'))

    for mode, output in result.predictions.items():
        assert output.device == data.device
        torch.testing.assert_close(output.idx, data.idx)
        torch.testing.assert_close(output.target, data.target)
        assert output.predict.shape == ((24,) if mode == 'labels' else (24, 2))


@pytest.mark.parametrize('time_constraint', [None, timedelta(seconds=10)])
def test_cross_fit_publishes_the_per_fold_time_seen_by_metrics(time_constraint, monkeypatch):
    data = TensorData(Task(TaskTypesEnum.regression), DataTypesEnum.table, torch.randn(12, 2),
                      target=torch.randn(12), idx=np.arange(12))
    minutes = iter([100.0, 6.0])  # execution wrapper (incl. scoring), then cross-fitting

    class FakeTimer:
        def __enter__(self):
            self.minutes_from_start = next(minutes)
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr('fedot.core.pipelines.pipeline.Timer', FakeTimer)
    seen = []
    pipeline = Pipeline(PipelineNode('ridge'))

    pipeline.cross_fit(data, cv_folds=3, time_constraint=time_constraint,
                       on_result=lambda graph, result: seen.append(graph.computation_time))

    # 6 minutes of cross-fitting over 3 folds: one fold fit, as in CV; scoring time is excluded.
    assert seen == [2.0]
    assert pipeline.computation_time == 2.0
