import pytest

from pilot_shortcut import decide, evaluate


def test_visible_prefix():
    curve = list(range(60, 30, -1))
    assert decide(curve, [1000, 2000]) == dict(h88=30, h89=0)
    curve[20] = curve[19]
    assert decide(curve, [999, 3000]) == dict(h88=None, h89=None)
    assert decide(list(range(3000, 2970, -1)), [30, 50])['h88'] is None
    with pytest.raises(AssertionError):
        decide(curve + [.01], [40, 30])


def test_accounting():
    rows = {}
    for task in range(38):
        rows[task] = []
        for part in range(3):
            job = dict(task=task, part=part)
            p = dict(job=job, prefix=list(range(50, 20, -1)), counts=[600, 400, 900], split='x', budget=100)
            r = dict(job=job, n=1900, k=3, assess=950, splits={'': 'x'},
                     cells=dict(control=dict(rounds=90, budget=100), control_refit=dict(loss=.5, budget=90),
                                fixed=dict(loss=.5, budget=100)))
            rows[task].append((p, r))
    result = evaluate(rows, 'h88')
    assert result['passed'] and result['costs']['policy_trees'] == 3 * 114 * 130
    assert not evaluate(rows, 'h89')['passed']
    rows[0][0][1]['cells']['fixed']['loss'] = .54
    assert not evaluate(rows, 'h88')['passed']
