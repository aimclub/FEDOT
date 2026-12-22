from summarize_nested_stability import compare


def test_class_groups_and_harm():
    def row(k):
        return dict(k=k, assess=100, cells=dict(bounded_refit=dict(loss=.95), baseline_refit=dict(loss=1)))
    tasks = {i: [row(10 if i < 5 else 3) for _ in range(3)] for i in range(16)}
    for high in (True, False):
        assert compare(tasks, 'bounded', '_refit', high)['passed']
    tasks[0][0]['cells']['bounded_refit']['loss'] = 1.2
    assert not compare(tasks, 'bounded', '_refit', True)['passed']
    assert compare(tasks, 'bounded', '_refit', False)['passed']
    del tasks[15]
    assert not compare(tasks, 'bounded', '_refit', False)['passed']
