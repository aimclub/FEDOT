import numpy as np
import pytest
import torch
from torch import nn

from fedot.core.data.tensor_data.tensor_data import TensorData
from fedot.core.operations.implementations.models import neural
from fedot.core.operations.operation_parameters import OperationParameters
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum
from profiling.benchmark_neural_prediction_device import compare, parse_args, summarize


class NumericPreprocessor:
    def transform(self, numerical, categorical):
        return numerical, np.empty((len(numerical), 0), dtype=np.int64)


class Network(nn.Module):
    def __init__(self, tabm, classification):
        super().__init__()
        self.tabm = tabm
        self.classification = classification

    def forward(self, features, categorical=None):
        x = features[:, 0]
        if self.classification:
            result = torch.stack((x, -x, x * 0.2 + 0.3), dim=1)
        else:
            result = x.unsqueeze(1)
        if self.tabm:
            result = torch.stack((result, result * 0.5 + 0.1), dim=1)
        return result


@pytest.mark.unit
@pytest.mark.parametrize('family,classification,model_class', [
    ('tabm', True, neural.TabMClassifier), ('tabm', False, neural.TabMRegressor),
    ('ft_transformer', True, neural.FTTransformerClassifier),
    ('ft_transformer', False, neural.FTTransformerRegressor),
    ('tab_resnet', True, neural.ResNetClassifier), ('tab_resnet', False, neural.ResNetRegressor),
])
@pytest.mark.parametrize('device_name', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_benchmark_compares_same_model(family, classification, model_class, device_name):
    device = torch.device(device_name)
    features = torch.arange(20, dtype=torch.float32, device=device).reshape(10, 2) / 5 - 2
    task = Task(TaskTypesEnum.classification if classification else TaskTypesEnum.regression)
    data = TensorData(features=features, task=task, data_type=DataTypesEnum.tabular,
                      idx=torch.arange(10, device=device), numerical_idx=[0, 1])
    model = model_class(OperationParameters(eval_batch_size=3))
    model.device_ = device
    model.preprocessor = NumericPreprocessor()
    model.model = Network(family == 'tabm', classification).to(device)
    model.classes_ = np.array([2, 10, 40])
    model.y_mean_, model.y_std_ = 3.5, 2.25
    result = compare(model, data, family, classification, warmup=1, repeats=2)
    assert result['max_abs_error'] < 1e-5
    assert result['speedup'] > 0
    for key in ('before', 'after'):
        assert len(result[key]['samples']) == 2
        peak = result[key]['median_peak_extra_allocated_bytes']
        assert (peak is None) if device.type == 'cpu' else (peak >= 0)


@pytest.mark.unit
def test_summary_uses_median_and_does_not_invent_cpu_memory():
    result = summarize([{'ms': ms, 'peak_allocated_bytes': None,
                         'peak_extra_allocated_bytes': None} for ms in [1, 2, 100]])
    assert result['median_ms'] == 2
    assert result['median_peak_extra_allocated_bytes'] is None


@pytest.mark.unit
def test_rejects_invalid_repeat_count():
    with pytest.raises(SystemExit):
        parse_args(['--repeats', '0'])


@pytest.mark.unit
def test_old_prediction_path_is_rejected():
    from types import SimpleNamespace

    model = SimpleNamespace(device_=torch.device('cpu'),
                            _predict_raw=lambda _: np.zeros((2, 3)))
    data = SimpleNamespace(features=torch.zeros(2, 2))
    with pytest.raises(RuntimeError, match='Apply patch #3'):
        compare(model, data, 'tabm', True, warmup=1, repeats=1)


@pytest.mark.unit
def test_cli_saves_json_report(tmp_path, monkeypatch):
    import json
    from profiling import benchmark_neural_prediction_device as benchmark

    monkeypatch.setattr(benchmark, 'build_case', lambda *args: (object(), object()))
    monkeypatch.setattr(benchmark, 'compare', lambda *args: {'speedup': 1.0})
    path = tmp_path / 'reports' / 'result.json'
    benchmark.main(['--models', 'tabm', '--tasks', 'regression', '--output', str(path)])
    report = json.loads(path.read_text(encoding='utf-8'))
    assert report['cases'] == [{'speedup': 1.0}]
    assert report['config']['models'] == ['tabm']
    assert 'torch' in report['environment']


@pytest.mark.unit
def test_cli_does_not_silently_replace_cuda_with_cpu(monkeypatch):
    from profiling import benchmark_neural_prediction_device as benchmark

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA requested but unavailable'):
        benchmark.main(['--device', 'cuda:0'])
