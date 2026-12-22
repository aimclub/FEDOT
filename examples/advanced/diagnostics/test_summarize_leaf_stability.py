import pytest

from summarize_leaf_stability import compare


def test_harm_and_mechanism():
    def row():
        return dict(status='valid', classes=10, cells=dict(
            combined=dict(loss=1., leaf_sha256='abc'),
            bounded=dict(loss=.96, maximum=.1, over=0, at=3, retained=50, paid=80, trees=500),
            smooth=dict(loss=.95, leaf_sha256='xyz', retained=50, paid=80, trees=500)))

    rows = {(str(t), f): row() for t in range(5) for f in range(8)}
    for arm in ('bounded', 'smooth'):
        assert compare(rows, arm)['passed']
    for f in range(8):
        rows['0', f]['cells']['bounded']['loss'] = 1.03
        rows['0', f]['cells']['smooth']['leaf_sha256'] = 'abc'
    assert not compare(rows, 'bounded')['passed']
    assert not compare(rows, 'smooth')['passed']
    rows['0', 0]['cells']['bounded']['maximum'] = .11
    with pytest.raises(AssertionError):
        compare(rows, 'bounded')
