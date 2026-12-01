import pytest
from examples.advanced.diagnostics.dependency_latency import dependency_latency,latency_admission


def test_shared_predecessor_counted_once():
    parents={'trunk':[],'a':['trunk'],'b':['trunk']};costs={'trunk':4.,'a':2.,'b':2.}
    assert dependency_latency(['a','b'],parents,costs)==8.
    assert latency_admission(['a','b'],parents,costs,9.)['kept']==['a','b']
    assert latency_admission(['a','b'],parents,costs,7.)['kept']==['a']


@pytest.mark.parametrize('parents,costs',[
    ({'a':['a']},{'a':1.}),({'a':['missing']},{'a':1.}),({'a':[]},{'a':float('nan')}),({'a':[]},{'a':-1.})])
def test_unknown_or_corrupt_cost_cannot_be_free(parents,costs):
    with pytest.raises(ValueError):dependency_latency(['a'],parents,costs)
