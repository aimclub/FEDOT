import json
from pathlib import Path

import pytest

from summarize_nested_refit import pool


def test_unequal_parts_and_horizon():
    root = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'
    plan = json.loads((root / 'h78-nested-refit-plan.json').read_text())
    rows = []
    for i, size in enumerate([1001, 1000, 1000]):
        n = 3001 - size
        early = dict(loss=1. + i, seconds=1., rate=.1, rounds=10, budget=40)
        rows.append(dict(job=dict(part=i), n=n, k=2, assess=size,
                         splits={'': [[n - 400, 'a'], [400, 'b']], '_refit': [[n, 'c'], [0, None]]},
                         cells=dict(control=early, control_refit=dict(early, budget=10))))
    out = pool(plan, rows)
    assert out['loss']['adaptive_refit'] == pytest.approx(6001 / 3001)
    rows[0]['cells']['control_refit']['budget'] = 11
    with pytest.raises(AssertionError):
        pool(plan, rows)
