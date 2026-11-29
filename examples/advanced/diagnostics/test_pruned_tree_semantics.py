from examples.advanced.diagnostics.audit_pruned_tree_semantics import semantic_trees


def test_feature_renumbering_is_ignored_but_model_changes_are_not():
    a={'feature_names':['constant','x'],'tree_info':[{'tree_structure':{'split_feature':1,'threshold':2,
       'left_child':{'leaf_value':.1},'right_child':{'leaf_value':.9}}}]}
    b={'feature_names':['x'],'tree_info':[{'tree_structure':{'split_feature':0,'threshold':2,
       'left_child':{'leaf_value':.1},'right_child':{'leaf_value':.9}}}]}
    assert semantic_trees(a)==semantic_trees(b)
    assert a['tree_info'][0]['tree_structure']['split_feature']==1
    b['tree_info'][0]['tree_structure']['threshold']=3
    assert semantic_trees(a)!=semantic_trees(b)
