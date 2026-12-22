import json
from pathlib import Path
import sys
from unittest.mock import patch
import time

import numpy as np
import pandas as pd
import pytest

from leaf_stability import arms, audit, base, experiment, transfer, updates
from run_leaf_stability import command, jobs, queue


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h76-leaf-stability-plan.json'
    plan = json.loads(path.read_text())
    batches = [jobs(plan, h) for h in queue.HOSTS]
    assert list(map(len, batches)) == [8, 8, 24]
    assert len({(j['task'], j['fold']) for b in batches for j in b}) == 40
    job = batches[0][0]
    assert 'fedot.h76.medium.Fashion-MNIST.fold1.stability' in command(tmp_path, tmp_path, tmp_path, job)
    for name, cfg in arms(9000).items():
        assert cfg == dict(transfer.arms(9000)['combined'], **plan['rules'][name])


def test_updates_skip_initial_bias():
    text = 'leaf_value=-4 -3\n' * 3 + 'leaf_value=-0.1 0.11 0.01\n'
    assert updates(text, 3) == dict(leaves=3, maximum=.11, over=1, at=1)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
@pytest.mark.parametrize('k,n', [(10, 1600), (100, 5500)])
def test_stability(tmp_path, k, n):
    x = pd.DataFrame(np.random.RandomState(104876 + k).normal(size=(n + 60, 6)), columns=list('abcdef'))
    x['g'] = pd.Categorical(np.arange(n + 60) % 7)
    y = np.arange(n + 60) % k
    x['a'] += y * 4 / k
    ref = tmp_path / 'reference'
    ref.mkdir()
    np.save(ref / 'train.npy', y[:n])
    with base.threadpool_limits(limits=8), patch.object(base, 'arms', transfer.arms), \
            patch.object(base, 'inspect_model', transfer.inspect):
        transfer.fit('combined', x[:n], y[:n], x[n:], ref, time.monotonic() + 3240)
    experiment(x[:n], y[:n], x[n:], tmp_path)
    cells = audit(tmp_path, ref)['cells']
    assert cells.keys() == {'bounded', 'smooth', 'combined'}
    assert cells['bounded']['maximum'] <= .100000001
    assert cells['bounded']['at'] > 0 and cells['combined']['over'] > 0
    path = tmp_path / 'bounded.json'
    rec = json.loads(path.read_text())
    path.rename(tmp_path / 'original.json')
    rec['split'][0][1] = 'corrupt'
    path.write_text(json.dumps(rec))
    with pytest.raises(AssertionError):
        audit(tmp_path, ref)
