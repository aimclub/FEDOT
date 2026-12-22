import json
from pathlib import Path

import pytest

from summarize_one_pass import check, horizons, key, pool


def test_transfer():
    root = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'
    plan = json.loads((root / 'h82-one-pass-plan.json').read_text())
    rows = {key(r): r for h in plan['hosts']
            for r in json.loads((root / f'h78-{h}.json').read_text())['results']}
    for (task, part), ref in rows.items():
        assert horizons(rows, ref) == plan['horizons'][task][str(part)]
    target = next(iter(rows.values()))
    before = horizons(rows, target)
    for row in rows.values():
        if key(row)[0] == key(target)[0]:
            row['cells']['control']['rounds'] = 1
    assert horizons(rows, target)['transfer'] == before['transfer']


def test_reuse_and_weighting():
    h = dict(paid=80, fixed=100, transfer=80)
    cell = dict(loss=1., seconds=.2, rounds=80, budget=80, rate=.1)
    rows = [dict(job=dict(task='fixture', part=i, seed=104732, horizons=h, fold=3),
                 n=10 - n, assess=n, k=3, fits=1, splits={'_refit': [[10 - n, 'abc'], [0, None]]},
                 cells=dict(control=cell, control_refit=cell, transfer=cell,
                            fixed=dict(cell, budget=100, rounds=100, loss=i + 1.)))
            for i, n in enumerate((4, 3, 3))]
    for row in rows:
        check(row, row, h)
    row['cells']['control_refit'] = row['cells']['transfer'] = dict(cell, rounds=78)
    check(row, row, h)
    assert row['cells']['control_refit']['budget'] == 80
    assert pool(rows)['fixed'] == 1.9
    row['cells']['transfer'] = dict(cell, loss=.9)
    with pytest.raises(AssertionError):
        check(row, row, h)
    with pytest.raises(AssertionError):
        pool(rows[:2])
