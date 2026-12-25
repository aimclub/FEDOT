from pilot_dominance import dominated, progress


def test_retain_faster_candidate():
    baseline = [.4]*20+[.2]*10
    assert progress(.1, baseline, [.3]*20)
    assert not dominated(.1, baseline, [.3]*20)
    assert dominated(.1, baseline, [.41]*20)
    assert not dominated(.1, baseline, [.08]+[.41]*19)


def test_same_cost_or_lower():
    baseline = [.3]*29+[.2]
    assert dominated(.1, baseline, [.21]*40)
    assert not dominated(.1, baseline, [.19]*40)
    assert not dominated(.1, baseline[:20], [.5]*15)
