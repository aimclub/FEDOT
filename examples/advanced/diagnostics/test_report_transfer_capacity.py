import pytest

from report_transfer_capacity import report


def test_locked_choice_even_when_worse():
    frozen = {'x': dict(metric='logloss', menu=['a', 'b', 'c'],
                        choices=dict(transfer='a', base='b', six='c'))}
    data = {'x': dict(metric='logloss', choice=dict(default='b', selected='c'),
                      scores=dict(a=.5, b=.3, c=.2))}
    result = report(frozen, data)
    assert result['tasks']['x']['scores']['transfer'] == .5
    assert result['descriptive_outer']['base']['logloss']['losses'] == 1
    with pytest.raises(AssertionError):
        report(frozen, {})
