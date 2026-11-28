from copy import deepcopy
import pytest
from split_structure_contract import classify_dump


def tree(split=False):
    node=dict(leaf_value=1.25,leaf_count=48)
    if split:
        node=dict(split_index=0,split_feature=0,split_gain=1.,
                  left_child=dict(leaf_index=0,leaf_value=1.25,leaf_count=24),
                  right_child=dict(leaf_index=1,leaf_value=1.25,leaf_count=24))
    return dict(tree_info=[dict(tree_index=0,num_leaves=2 if split else 1,tree_structure=node)])


def test_constant_nonzero_leaf_is_completed_no_split():
    assert classify_dump(tree(),True)['status']=='completed_no_splits'


def test_equal_leaf_values_do_not_erase_real_split():
    assert classify_dump(tree(True),True)['status']=='completed_with_splits'


def test_late_tree_split_is_not_ignored():
    d=tree();late=tree(True)['tree_info'][0];late['tree_index']=1;d['tree_info'].append(late)
    assert classify_dump(d,True)['split_count']==1


@pytest.mark.parametrize('fault',['header','branch','ambiguous','nan','lineage','empty'])
def test_corrupt_dump_rejected(fault):
    d=deepcopy(tree(True));t=d['tree_info'][0];n=t['tree_structure']
    if fault=='header':t['num_leaves']=1
    elif fault=='branch':del n['right_child']
    elif fault=='ambiguous':n['leaf_value']=0
    elif fault=='nan':n['left_child']['leaf_value']=float('nan')
    elif fault=='lineage':n['right_child']['leaf_index']=0
    else:d['tree_info']=[]
    with pytest.raises(ValueError):classify_dump(d,True)


def test_partial_fit_is_not_successfully_degenerate():
    with pytest.raises(ValueError):classify_dump(tree(),False)
