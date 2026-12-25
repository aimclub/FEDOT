import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from retained_score_refit import EPS, losses, replay
from run_retained_score_refit import jobs, command, ValidatedQueue


def test_native_floor():
    result = losses(np.array([1., 1e-20, .5]))
    assert result['below'] == 1 and result['raw'] > result['clipped']
    assert result['clipped'] == pytest.approx(-np.log(.5*EPS)/3)
    assert losses(np.array([0.]))['clipped'] == pytest.approx(-np.log(EPS))
    with pytest.raises(AssertionError):
        losses(np.array([np.nan]))


def test_no_repeat(tmp_path):
    queue = jobs(dict(hypothesis='H121', folds=[1, 2]), 'dysprosium')
    args = command(tmp_path, tmp_path, tmp_path, queue[0])
    assert 'fedot.h121.large.Dionis.fold1.endpoint' in args
    assert sum(a.startswith('--extra=f._prior_pilot=') for a in args) == 1
    assert sum(a.startswith('--extra=f._second_pilot=') for a in args) == 1
    failed = tmp_path/'jobs/fold1/FAILED'
    failed.parent.mkdir(parents=True)
    failed.touch()
    with patch('run_retained_score_refit.STAGE', tmp_path), patch('time.strftime', return_value='2026-12-24'):
        with pytest.raises(RuntimeError):
            list(ValidatedQueue(queue))


@pytest.mark.skipif(sys.platform == 'win32', reason='Requires the frozen H119 synthetic evidence')
def test_no_fit_replay(tmp_path):
    from fedot.core.pipelines.pipeline import Pipeline
    from lightgbm import LGBMClassifier
    source = Path(__file__).resolve().parent.with_name('continue-stopped-pilot-20261225')/'preflight'
    x = pd.DataFrame(np.random.RandomState(104872).normal(size=(120, 4)), columns=list('abcd'))
    expected = json.loads((source/'smoke1/selection.json').read_text())
    with patch.object(Pipeline, 'fit', side_effect=AssertionError), patch.object(
            LGBMClassifier, 'fit', side_effect=AssertionError):
        selected = replay(x[:90], np.arange(90) % 3, tmp_path, source/'fixture1/evidence', source/'smoke1', 104916)
    assert selected == (expected['rate'], expected['horizon'])
