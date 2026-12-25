import base64
import hashlib
import json
import zlib

import pytest

import collect_h155 as c
from run_h155 import jobs, run_name


def test_no_early_scores(monkeypatch):
    def forbidden(*args):
        raise AssertionError('No audit download before all queues finish')

    monkeypatch.setattr(c, 'remote', forbidden)
    pins = {h: h for h in c.HOSTS}
    rows = [dict(host=h, manifest=h, ready=True, terminal=True, stopped=False,
                 completed=260, failed=0) for h in c.HOSTS]
    for change in [dict(ready=False), dict(terminal=False), dict(stopped=True),
                   dict(completed=259), dict(manifest='other')]:
        assert c.receive({}, pins, [*rows[:2], dict(rows[2], **change)]) is None
    assert c.receive({}, pins, rows[:2]) is None


def test_collect_terminal_files(tmp_path, monkeypatch):
    plan = dict(hypothesis='H155', seed_base=105155, constraint='1h8c', threads=8,
                tasks=[dict(name=str(i), suite='small', openml_task_id=i) for i in range(39)],
                folds=list(range(10)))
    pins = {h: h for h in c.HOSTS}
    c.save(tmp_path/'h155-manifests.json', pins)
    c.save(tmp_path/'h155-evolution-h106-plan.json', plan)

    def fake(host, script):
        if script == c.READ_STATUS:
            return json.dumps(dict(host=host, manifest=host, ready=True, terminal=True,
                                   stopped=False, completed=260, failed=0, total=260)).encode()
        records = [dict(j, job=run_name(j), logloss=1., status='valid', reported=.8,
                        metric='auc', label_digest='abc', rows=30, active=0, selected=[],
                        second=0, duration=5) for j in jobs(plan, host)]
        raw = json.dumps(dict(records=records, host=host, manifest=host)).encode()
        return hashlib.sha256(raw).hexdigest().encode()+b' '+base64.b64encode(zlib.compress(raw))

    monkeypatch.setattr(c, 'remote', fake)
    c.collect(tmp_path)
    summary = json.loads((tmp_path/'h155-summary.json').read_bytes())
    assert summary['valid_pairs'] == 390 and not summary['passed']
    with pytest.raises(FileExistsError):
        c.collect(tmp_path)
