from pathlib import Path
import json
import pytest

from run_evolution_h106 import HOSTS, jobs, run_name
from summarize_evolution_h106 import summarize


def test_paired_coverage():
    root = Path(__file__).resolve().parent
    file = root/'protocol.json'
    if not file.exists():
        file = root.parents[2]/'docs/source/benchmarks/h155-evolution-h106-plan.json'
    plan = json.loads(file.read_text())
    reports = []
    for h in HOSTS:
        records = [dict(j, job=run_name(j), logloss=.95 if j['side']=='candidate' else 1.,
                        status='valid', reported=.8, metric='auc', label_digest='abc',
                        rows=30, active=0, selected=[], second=0, duration=5) for j in jobs(plan, h)]
        reports.append(dict(records=records, host=h, manifest=h))
    pins = {h:h for h in HOSTS}
    assert summarize(plan, reports, pins)['passed']
    reports[0]['records'][0]['status'] = 'failed'
    partial = summarize(plan, reports, pins)
    assert not partial['passed'] and partial['valid_pairs'] == 389
    reports[0]['records'][2]['label_digest'] = 'other'
    with pytest.raises(AssertionError):
        summarize(plan, reports, pins)


def test_native_choice(monkeypatch):
    import sys
    if sys.platform == 'win32':
        # Load the pure rule without requiring PyArrow's optional Windows dataset DLL.
        from importlib.util import module_from_spec, spec_from_file_location
        path = Path(__file__).resolve().parents[3]/'fedot/api/experimental/adaptive_lightgbm.py'
        spec = spec_from_file_location('fedot.api.experimental.adaptive_lightgbm', path)
        rule = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, rule)
        spec.loader.exec_module(rule)
    from audit_evolution_h106 import verify_choice
    p = dict(rate=.1, evaluated=100, rounds=100, loss=.5)
    item = dict(n=30000, k=2, leaves=32, rate=.1, pilots=[p, dict(p, rate=.2)], rounds=100, horizon=100,
                caps=[90., 120., 150.], budget=270.)
    verify_choice(item)
    with pytest.raises(AssertionError):
        verify_choice(dict(item, rate=.2))
