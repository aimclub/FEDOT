import json

import pytest
import torch

from profiling.benchmark_neural_prediction_device import main


@pytest.mark.integration
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_prediction_benchmark_compares_fitted_models(device, tmp_path):
    pytest.importorskip('rtdl_revisiting_models')
    output = tmp_path / 'report.json'
    main(['--models', 'tab_resnet', '--device', device, '--train-rows', '64', '--rows', '17',
          '--batch-size', '8', '--epochs', '1', '--warmup', '1', '--repeats', '2', '--output', str(output)])

    report = json.loads(output.read_text(encoding='utf-8'))
    assert {case['task'] for case in report['cases']} == {'classification', 'regression'}
    for case in report['cases']:
        assert case['device'] == device
        assert case['max_abs_error'] < 1e-5
        for key in ('before', 'after'):
            assert case[key]['median_ms'] > 0
            peak = case[key]['median_peak_extra_allocated_bytes']
            assert (peak is None) if device == 'cpu' else (peak >= 0)


@pytest.mark.unit
def test_cli_does_not_silently_replace_cuda_with_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA requested but unavailable'):
        main(['--device', 'cuda:0'])
