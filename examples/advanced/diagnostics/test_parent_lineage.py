from parent_lineage import lineage


def test_retention_and_stale_parent():
    pool = {'new': {'parent_operator': {'parent_individuals': ['old']}}}
    assert lineage(pool, {'old', 'a', 'b'}, {'a', 'b'}, {'a', 'new'}) == (set(), {'old'})


def test_trace_through_crossover():
    pool = {u: {'parent_operator': {'parent_individuals': v}}
            for u, v in [('new', ['cross']), ('cross', ['a', 'b']), ('orphan', ['missing'])]}
    assert lineage(pool, {'a', 'b'}, {'a', 'b'}, {'new', 'orphan'}) == ({'a', 'b'}, {'missing'})
