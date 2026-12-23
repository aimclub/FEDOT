import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from run_rare_components import command, jobs, queue
from rare_components import audit, configs, experiment, nested, support


def test_jobs(tmp_path):
    here = Path(__file__).resolve().parent
    path = here / 'protocol.json'
    if not path.exists():
        path = here.parents[2] / 'docs/source/benchmarks/h110-rare-components-plan.json'
    plan = json.loads(path.read_text())
    batch = jobs(plan, 'ruthenium')
    assert len({queue.run_name(j) for j in batch}) == 18
    args = command(tmp_path, tmp_path, tmp_path, batch[0])
    assert 'fedot.h110.medium.APSFailure.fold0.components' in args
    assert 'APSFailure.fold0.rare' in args[-1]
    with pytest.raises(AssertionError):
        jobs(plan, 'copper')


def test_single_change():
    cfg = configs(20000, 2, 88)
    assert cfg['bound'].pop('max_delta_step') == 1
    assert cfg['smooth'].pop('path_smooth') == 20
    assert cfg['bound'] == cfg['smooth'] == nested.config(support.settings(20000, 2)['control'], 88)


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen host runtime')
def test_real(tmp_path):
    import pandas as pd
    import time
    import plain_horizon
    from test_plain_horizon import write_reference
    n = 1500
    x = pd.DataFrame(np.random.RandomState(104910).normal(size=(n + 60, 6)), columns=list('abcdef'))
    y = (np.arange(n) % 25 == 0).astype(int)
    source, control = tmp_path / 'reference', tmp_path / 'plain'
    source.mkdir()
    control.mkdir()
    write_reference(source, 15, 33)
    train, assess = support.partition(y, 0)
    np.savez(source / 'partition.npz', y=y, train=train, assess=assess)
    cfg = dict(support.settings(len(train), 2)['control'], max_delta_step=1., path_smooth=20.)
    with patch.object(nested, 'inspect_model', support.leaf.inspect):
        nested.fit(x[:n], y, train, assess, 'joint_refit', nested.config(cfg, 33), source, time.monotonic() + 324)
    plain_horizon.experiment(x[:n], y, x[n:], control, source)
    p, _ = experiment(x[:n], y, x[n:], tmp_path, source)
    assert p.shape == (60, 2)
    result = audit(tmp_path, source, control)
    assert all(s['detail']['rare_count'] == 12 for s in result['cells'].values())
    np.savez(tmp_path / 'smooth.npz', idx=assess[::-1], p=p)
    with pytest.raises(AssertionError):
        audit(tmp_path, source, control)
