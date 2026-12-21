import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fedot.core.operations.operation_execution import ensure_execution_device_available
from fedot.core.pipelines import template as template_module
from fedot.core.pipelines.node import PipelineNode
from fedot.core.pipelines.pipeline import Pipeline
from tests.core.operations.test_operation_execution import data_for

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _save(pipeline: Pipeline, path: Path) -> Path:
    pipeline.save(str(path), create_subdir=False, is_datetime_in_path=False)
    return path / f'{path.name}.json'


def _fitted_pipeline(device='cpu') -> Pipeline:
    pipeline = Pipeline(PipelineNode('rf'))
    pipeline.fit(data_for('rf', device))
    return pipeline


def test_saved_pipeline_records_execution_device_and_loads_on_it(tmp_path):
    path = _save(_fitted_pipeline(), tmp_path / 'saved')

    assert json.loads(path.read_text())['nodes'][0]['execution_device'] == 'cpu'
    loaded = Pipeline().load(str(path))
    assert loaded.predict(replace(data_for('rf'), target=None)).predict.shape[0] == 40


def test_unavailable_execution_device_fails_before_unpickling(tmp_path, monkeypatch):
    path = _save(_fitted_pipeline(), tmp_path / 'saved')
    description = json.loads(path.read_text())
    description['nodes'][0]['execution_device'] = f'cuda:{torch.cuda.device_count() + 7}'
    path.write_text(json.dumps(description))
    monkeypatch.setattr(template_module.joblib, 'load', lambda *args: pytest.fail('Device-bound state unpickled'))

    with pytest.raises(RuntimeError, match=r"'rf' is bound to execution device 'cuda:\d+', which is unavailable"):
        Pipeline().load(str(path))


def test_pipeline_without_execution_metadata_still_loads(tmp_path):
    path = _save(_fitted_pipeline(), tmp_path / 'saved')
    description = json.loads(path.read_text())
    del description['nodes'][0]['execution_device']
    path.write_text(json.dumps(description))

    assert Pipeline().load(str(path)).root_node.fitted_operation is not None


@pytest.mark.parametrize('device,cuda_available,count,expected', [
    ('cpu', False, 0, True),
    ('cuda:0', False, 0, False),
    ('cuda', True, 1, True),
    ('cuda:1', True, 1, False),
])
def test_execution_device_availability(monkeypatch, device, cuda_available, count, expected):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
    if expected:
        ensure_execution_device_available(torch.device(device), 'rf')
    else:
        with pytest.raises(RuntimeError, match='unavailable in this environment'):
            ensure_execution_device_available(torch.device(device), 'rf')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('name,params', [
    ('rf', {}),
    ('xgboost', {'n_estimators': 2, 'max_depth': 2, 'use_eval_set': False}),
    ('torch_linear', {'epochs': 1, 'validation_fraction': 0}),
])
def test_gpu_pipeline_reports_missing_device_on_cpu_only_load(tmp_path, name, params):
    node = PipelineNode(name)
    node.parameters = params
    pipeline = Pipeline(node)
    pipeline.fit(data_for('rf', 'cuda:0'))
    path = _save(pipeline, tmp_path / 'saved')

    script = ('import sys\n'
              'from fedot.core.pipelines.pipeline import Pipeline\n'
              'try:\n'
              '    Pipeline().load(sys.argv[1])\n'
              'except RuntimeError as error:\n'
              '    print(error)\n')
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(REPOSITORY_ROOT)}
    completed = subprocess.run([sys.executable, '-c', script, str(path)], env=environment, cwd=REPOSITORY_ROOT,
                               capture_output=True, text=True, timeout=300)

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert f"{name!r} is bound to execution device 'cuda:0'" in completed.stdout
