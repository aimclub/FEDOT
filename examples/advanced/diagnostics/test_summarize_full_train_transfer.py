from copy import deepcopy

import pytest

from summarize_full_train_transfer import pair


def fixture():
    export = dict(rows=2, metric='auc', label_sha='abcd', paired=dict(combined=dict(logloss=.4, competition=.3)))
    pilot = dict(rate=.1, retained=21, paid=51, seconds=1.)
    old = dict(status='valid', n=18, classes=2, export='combined', cells={'combined': pilot})
    full = dict(old, seconds=4., split=[[18, 'train'], [0, None]], amlb_export=deepcopy(export),
                cells={'combined': dict(rate=.1, retained=20, budget=21, seconds=2.)})
    return old, dict(amlb_export=export), full


def test_reused_and_short():
    cells = pair(*fixture())
    assert cells['trial48_refit'] == cells['constant_refit']
    assert cells['trial48_refit']['rounds'] == 72 and cells['trial48_refit']['seconds'] == 3.


def test_pairing_guards():
    old, scores, full = fixture()
    full['amlb_export']['label_sha'] = 'mismatch'
    with pytest.raises(AssertionError):
        pair(old, scores, full)
    old, scores, full = fixture()
    full['cells']['combined']['budget'] = 22
    with pytest.raises(AssertionError):
        pair(old, scores, full)
