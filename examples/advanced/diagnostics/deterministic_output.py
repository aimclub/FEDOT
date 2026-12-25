"""Capture the native booster on return from training, before FEDOT root prediction."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import re
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

import root_output as previous


ARMS = ['auto', 'auto_omit', 'fixed', 'omit', 'support', 'fast']
BASE_PARAMS = previous.params


def partition(y):
    idx = np.arange(len(y))
    prior, held = next(StratifiedKFold(5, shuffle=True, random_state=104922).split(idx, y))
    parts = StratifiedKFold(16, shuffle=True, random_state=104929).split(prior, y[prior])
    old = [prior[next(parts)[1]] for _ in range(3)]
    assess = prior[next(parts)[1]]
    train = np.setdiff1d(idx, assess)
    assert not np.intersect1d(np.concatenate([held]+old), assess).size
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def profile(arm):
    assert arm in ARMS
    return {'auto': 'fixed', 'auto_omit': 'omit'}.get(arm, arm)


def params(arm):
    p = BASE_PARAMS(profile(arm))
    if arm not in ('auto', 'auto_omit'):
        p.update(deterministic=True, force_col_wise=True)
    return p


@contextmanager
def settings(arm):
    def config(name):
        assert name == profile(arm)
        return params(arm)
    with patch.multiple(previous, partition=partition, params=config):
        yield


def experiment(x, y, test, folder, arm):
    from lightgbm import LGBMClassifier
    original = LGBMClassifier.fit
    events = []

    def observe(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        t = time.monotonic()
        text = model.booster_.model_to_string(num_iteration=-1)
        digest = hashlib.sha256(text.encode()).hexdigest()
        events.append(dict(before=digest, seconds=time.monotonic()-t, arm=arm))
        return result

    with settings(arm), patch.object(LGBMClassifier, 'fit', observe):
        result = previous.experiment(x, y, test, folder, profile(arm))
    event, = events
    previous.prior.save(folder/'before-output.json', event)
    return result


def audit(folder, arm):
    with settings(arm):
        rec = previous.audit(folder, profile(arm))
    event = json.loads((folder/'before-output.json').read_text())
    assert event['arm'] == arm and 0 < event['seconds'] < rec['fit'] and len(event['before']) == 64
    with gzip.open(folder/'pilot.txt.gz', 'rt', encoding='utf8') as f:
        actual = dict(re.findall(r'^\[(\w+): (.*?)\]$', f.read(), re.M))
    for k in ['deterministic', 'force_col_wise', 'force_row_wise']:
        assert int(actual[k]) == int(params(arm).get(k, False))
    return dict(rec, before=event['before'], observer_seconds=event['seconds'],
                stable=event['before'] == rec['hashes']['booster'])


def run(dataset, config):
    arm = config.framework_params.get('_det_arm', 'support')
    base = previous.prior.base
    with patch.object(base, 'experiment', lambda *args: experiment(*args, arm=arm)):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
