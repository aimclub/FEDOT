from pathlib import Path
import json

import pytest

from summarize_integrated_h106 import queue, jobs, summarize, training
from run_adaptive_leaf_joint import jobs as joint_jobs

BASE = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'


def test_paired():
    plan = json.loads((BASE/'h116-integrated-h106-plan.json').read_text())
    reports = []
    for h in queue.HOSTS:
        rows = []
        for j in jobs(plan, h):
            b = j['side'] == 'candidate'
            k = 2 if j['suite'] == 'small' else 4
            rows.append(dict(j, status='valid', n=200, k=k, rows=42, metric='auc' if k == 2 else 'logloss',
                             train_sha='a', split=[], label_sha='b', logloss=.98 if b else 1.,
                             score=.81 if b else .80, pilots=2 if b else 1, duration=5, train=3, wall=12,
                             evaluated=62, retained=32, final=32, rate=.075 if b else .1))
        reports.append(dict(host=h, records=rows, verified=1544))
    result = summarize(plan, reports)
    assert result['passed'] and result['changed'] == 390
    assert result['auc_change']['value'] == pytest.approx(.01)
    assert result['logloss']['value'] == pytest.approx(.98)
    rows[0]['label_sha'] = 'mismatch'
    with pytest.raises(AssertionError):
        summarize(plan, reports)
    rows[0]['status'] = 'failed'
    incomplete = summarize(plan, reports)
    assert not incomplete['passed'] and incomplete['logloss']['pairs'] == 389


def test_train():
    plan = json.loads((BASE/'h117-adaptive-leaf-joint-plan.json').read_text())
    cell = dict(initial=dict(budget=100), extra=None, rate=.1, horizon=99, loss=1.)
    reports = [dict(host=h, records=[dict(job=j, status='valid', fits=4,
                                         results=dict(plain=cell, joint=dict(cell, loss=.96)))
                                    for j in joint_jobs(plan, h)]) for h in queue.HOSTS]
    assert training(plan, reports)['passed']
    reports[0]['records'][0]['status'] = 'failed'
    assert not training(plan, reports)['passed']
