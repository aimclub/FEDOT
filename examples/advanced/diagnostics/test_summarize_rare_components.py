from summarize_rare_components import passes


def test_minority_guard_and_coverage():
    loss = dict(pairs=18, wins=2, value=.99)
    minority = dict(tasks={'a': 1.02, 'b': .95})
    assert passes(loss, minority)
    assert not passes(loss, dict(tasks={'a': 1.021, 'b': .95}))
    assert not passes(dict(loss, wins=1), minority)
    assert not passes(dict(loss, pairs=17), minority)
    assert not passes(dict(loss, value=.9901), minority)
