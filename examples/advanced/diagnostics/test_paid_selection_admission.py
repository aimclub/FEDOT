import pytest
from examples.advanced.diagnostics.paid_selection_admission import selection_admission


def test_fast_fit_still_declined_when_selector_cannot_be_paid():
    r=selection_admission(baseline_seconds=10,candidate_seconds=5,selector_seconds=30,downstream_fits=5,remaining_seconds=60)
    assert not r['admitted'] and r['reasons']==['selector_not_amortized_within_fixed_workload']
    r=selection_admission(baseline_seconds=10,candidate_seconds=5,selector_seconds=20,downstream_fits=5,remaining_seconds=44)
    assert r['reasons']==['remaining_budget_insufficient']
    r=selection_admission(baseline_seconds=10,candidate_seconds=5,selector_seconds=20,downstream_fits=5,remaining_seconds=45)
    assert r['admitted']


@pytest.mark.parametrize('field,value',[('selector_seconds',float('nan')),('remaining_seconds',-1),
    ('candidate_seconds',0),('baseline_seconds',True),('downstream_fits',True),('downstream_fits',2.5)])
def test_unknown_or_invalid_cost_cannot_admit(field,value):
    costs=dict(baseline_seconds=10,candidate_seconds=5,selector_seconds=20,downstream_fits=5,remaining_seconds=60)
    costs[field]=value
    with pytest.raises(ValueError):selection_admission(**costs)
