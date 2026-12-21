"""Compare pre/post patch-3 prediction on the same fitted neural model."""
import argparse
import copy
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def legacy_predict(model, data, family, classification):
    """Reproduce the original PR #1479 prediction path, including output wrapping."""
    from fedot.core.operations.implementations.models.neural import as_numpy, as_torch

    original = data.get_not_encoded_data()
    x_num, x_cat = model.preprocessor.transform(as_numpy(original.numerical_features), original.categorical_features)
    x_num = as_torch(x_num, dtype=torch.float32, device=model.device_)
    x_cat = as_torch(x_cat, dtype=torch.long, device=model.device_)
    model.model.eval()
    batch_size = model.params.get('eval_batch_size', 1024)
    predictions = []
    for idx in torch.arange(len(x_num), device=model.device_).split(batch_size):
        if family == 'tabm':
            raw = model.model(x_num[idx], x_cat[idx])
        else:
            raw = model._forward(x_num[idx], x_cat[idx])
        predictions.append(raw.detach().cpu())
    prediction = as_numpy(torch.cat(predictions))
    if classification:
        prediction = as_numpy(F.softmax(as_torch(prediction), dim=-1))
        if family == 'tabm':
            prediction = prediction.mean(axis=1)
    else:
        prediction = prediction.squeeze(-1)
        if family == 'tabm':
            prediction = prediction.mean(axis=1)
        prediction = prediction * model.y_std_ + model.y_mean_
    return model._output(data, prediction)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure(predict, device):
    """Time the whole prediction, including preprocessing and output conversion."""
    synchronize(device)
    if device.type == 'cuda':
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    output = predict()
    synchronize(device)
    elapsed = (time.perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    del output
    return {'ms': elapsed, 'peak_allocated_bytes': peak,
            'peak_extra_allocated_bytes': peak - initial if peak is not None else None}


def summarize(samples):
    times = [s['ms'] for s in samples]
    memory = [s['peak_extra_allocated_bytes'] for s in samples
              if s['peak_extra_allocated_bytes'] is not None]
    peaks = [s['peak_allocated_bytes'] for s in samples if s['peak_allocated_bytes'] is not None]
    return {'median_ms': statistics.median(times), 'min_ms': min(times), 'max_ms': max(times),
            'median_peak_extra_allocated_bytes': statistics.median(memory) if memory else None,
            'max_peak_allocated_bytes': max(peaks) if peaks else None, 'samples': samples}


def compare(model, data, family, classification, warmup=3, repeats=10):
    if warmup < 1 or repeats < 1:
        raise ValueError('warmup and repeats must be positive')
    device = data.features.device
    if device != model.device_:
        raise ValueError('Benchmark requires the same model and data device')
    raw = model._predict_raw(data)
    if not isinstance(raw, torch.Tensor) or raw.device != device:
        raise RuntimeError('Apply patch #3 before running this benchmark')
    del raw
    # The previous fit stored target scaling as host floats, not CUDA tensors.
    legacy_model = copy.copy(model)
    if not classification:
        legacy_model.y_mean_ = float(model.y_mean_)
        legacy_model.y_std_ = float(model.y_std_)

    def before(): return legacy_predict(legacy_model, data, family, classification)
    def after(): return model.predict_proba(data) if classification else model.predict(data)
    expected, actual = before().predict, after().predict
    if expected.device != device or actual.device != device:
        raise AssertionError('Prediction device differs from input data device')
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    max_error = float((expected - actual).abs().max().item())
    if classification:
        # Also check original class labels, independently of timed probabilities.
        indices = expected.argmax(dim=1).cpu().numpy()
        labels = torch.as_tensor(model.classes_[indices], device=device)
        torch.testing.assert_close(model.predict(data).predict, labels, rtol=0, atol=0)
    del expected, actual
    for _ in range(warmup):
        before()
        after()
    samples = {'before': [], 'after': []}
    functions = {'before': before, 'after': after}
    for i in range(repeats):
        # Alternate order to reduce systematic warm-cache/thermal bias.
        for name in ('before', 'after') if i % 2 == 0 else ('after', 'before'):
            samples[name].append(measure(functions[name], device))
    old, new = (summarize(samples[name]) for name in ('before', 'after'))
    return {'family': family, 'task': 'classification' if classification else 'regression',
            'prediction': 'full_probs' if classification else 'values',
            'rows': len(data.features), 'device': str(device), 'max_abs_error': max_error,
            'before': old, 'after': new, 'speedup': old['median_ms'] / new['median_ms'],
            'latency_reduction_pct': 100 * (1 - new['median_ms'] / old['median_ms'])}


def build_case(args, family, classification, device):
    """Train a real FEDOT implementation once; use independent synthetic test features."""
    from fedot.core.data.tensor_data.tensor_data import TensorData
    from fedot.core.operations.implementations.models import neural
    from fedot.core.operations.operation_parameters import OperationParameters
    from fedot.core.repository.dataset_types import DataTypesEnum
    from fedot.core.repository.tasks import Task, TaskTypesEnum

    classes = {'tabm': (neural.TabMClassifier, neural.TabMRegressor),
               'ft_transformer': (neural.FTTransformerClassifier, neural.FTTransformerRegressor),
               'tab_resnet': (neural.ResNetClassifier, neural.ResNetRegressor)}
    generator = torch.Generator().manual_seed(args.seed)
    train = torch.randn(args.train_rows, args.features, generator=generator)
    test = torch.randn(args.rows, args.features, generator=generator)
    signal = train[:, 0] + train[:, 1] * 0.5
    if classification:
        # Balanced numeric labels deliberately differ from internal indices.
        target = torch.empty(args.train_rows, dtype=torch.long)
        target[signal.argsort()] = (torch.arange(args.train_rows) * args.classes // args.train_rows) * 10 + 2
        task = Task(TaskTypesEnum.classification)
    else:
        target = signal
        task = Task(TaskTypesEnum.regression)

    def data(features, y=None):
        return TensorData(features=features.to(device), target=None if y is None else y.to(device),
                          idx=torch.arange(len(features), device=device), task=task,
                          data_type=DataTypesEnum.tabular, numerical_idx=list(range(args.features)))

    params = dict(device=str(device), random_state=args.seed, n_jobs=args.threads,
                  n_epochs=args.epochs, patience=1, d_block=32, n_blocks=1,
                  eval_batch_size=args.batch_size, batch_size=64)
    if family == 'tabm':
        params['tabm_k'] = args.members
        params['num_emb_n_bins'] = 0
    elif family == 'ft_transformer':
        params['attention_n_heads'] = 4
    model = classes[family][0 if classification else 1](OperationParameters(**params))
    model.fit(data(train, target))
    return model, data(test)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=['tabm', 'ft_transformer', 'tab_resnet'],
                        default=['tabm', 'ft_transformer', 'tab_resnet'])
    parser.add_argument('--tasks', nargs='+', choices=['classification', 'regression'],
                        default=['classification', 'regression'])
    parser.add_argument('--device', default='cpu')
    for name, default in [('rows', 10000), ('train-rows', 512), ('features', 16), ('classes', 3),
                          ('members', 8), ('batch-size', 1024), ('epochs', 2), ('threads', 1),
                          ('warmup', 3), ('repeats', 10), ('seed', 42)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--output', type=Path, default=Path('reports/neural_prediction_benchmark.json'))
    args = parser.parse_args(argv)
    for name in ('rows', 'train_rows', 'features', 'classes', 'members', 'batch_size',
                 'epochs', 'threads', 'warmup', 'repeats'):
        if getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.features < 2 or args.classes < 2 or args.train_rows < max(64, 5 * args.classes):
        parser.error('Require at least 2 features/classes and max(64, 5 * classes) training rows')
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA are supported by this benchmark')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no implicit CPU fallback')
        device = torch.device('cuda', device.index if device.index is not None else torch.cuda.current_device())
    torch.set_num_threads(args.threads)
    report = {'config': {**vars(args), 'output': str(args.output)},
              'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                              'torch': str(torch.__version__), 'numpy': np.__version__,
                              'cuda_runtime': torch.version.cuda,
                              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
              'protocol': 'same fitted model; legacy CPU postprocessing vs patched production prediction',
              'cases': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for family in args.models:
        for task in args.tasks:
            model, data = build_case(args, family, task == 'classification', device)
            result = compare(model, data, family, task == 'classification', args.warmup, args.repeats)
            report['cases'].append(result)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print(f'{family}/{task}: {result["speedup"]:.3f}x speedup', flush=True)
            del model, data
    return report


if __name__ == '__main__':
    main()
