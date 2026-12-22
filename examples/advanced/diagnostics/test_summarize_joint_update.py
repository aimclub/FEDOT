from summarize_joint_update import compare


def test_changed_only_and_harm_guard():
    rows = {k: [dict(assess=n, cells=dict(joint={}, joint_refit=dict(loss=1.),
                                         uncapped={}, uncapped_refit=dict(loss=.9)))
                for n in (2, 2, 3)] for k in range(5)}
    for r in rows[0]:
        del r['cells']['uncapped'], r['cells']['uncapped_refit']
    result = compare(rows, 'uncapped', 'joint', '_refit')
    assert result['passed'] and result['n'] == 4
    rows[1][-1]['cells']['uncapped_refit']['loss'] = 1.3
    result = compare(rows, 'uncapped', 'joint', '_refit')
    assert result['value'] < .99 and not result['passed']
