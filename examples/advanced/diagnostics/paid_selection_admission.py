"""Experimental prospective resource gate for a paid feature selector.

Derived from audited H39. Pure cost planning, no model/labels/default changes.
An estimate can decline an experiment; admission is not a runtime guarantee.
"""
import math
from numbers import Integral,Real


def selection_admission(*,baseline_seconds,candidate_seconds,selector_seconds,downstream_fits,remaining_seconds):
    if isinstance(downstream_fits,bool) or not isinstance(downstream_fits,Integral) or downstream_fits<1:
        raise ValueError('Need an explicit positive fixed fit count')
    for name,value in [('baseline',baseline_seconds),('candidate',candidate_seconds),
                       ('selector',selector_seconds),('remaining',remaining_seconds)]:
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0:
            raise ValueError('Invalid cost: '+name)
    if baseline_seconds==0 or candidate_seconds==0:raise ValueError('Model costs must be positive')
    control=downstream_fits*baseline_seconds
    proposed=selector_seconds+downstream_fits*candidate_seconds
    reasons=[]
    if candidate_seconds>.9*baseline_seconds:reasons.append('less_than_10_percent_measured_work_reduction')
    if proposed>control:reasons.append('selector_not_amortized_within_fixed_workload')
    if proposed>remaining_seconds:reasons.append('remaining_budget_insufficient')
    return dict(admitted=not reasons,reasons=reasons,control_seconds=control,proposed_seconds=proposed,
                downstream_fits=int(downstream_fits),remaining_seconds=remaining_seconds,
                scope='cost screen only; needs valid quality/lineage gates and hard process limits')
