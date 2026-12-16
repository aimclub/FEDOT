from parent_rank import classify, group


def test_primary():
    assert classify([.5, .2], [.5, .3]) == 'tie'
    assert classify([.4, .4], [.5, .1]) == 'stronger'
    assert classify([.6, .1], [.5, .3]) == 'weaker'


def test_pairs():
    assert group([dict(tail=t, adjacent=a) for t, a in
                  [(True, True), (False, True), (False, True), (True, False)]]) == [4, 2, 3, 1, 2]
