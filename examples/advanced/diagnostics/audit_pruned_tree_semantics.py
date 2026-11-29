"""Read-only semantic tree audit: distinguish schema reduction from learned change."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path


def semantic_trees(dump):
    result=deepcopy(dump['tree_info']);used=set()
    def visit(node):
        if 'split_feature' in node:
            name=dump['feature_names'][node['split_feature']];used.add(name);node['split_feature']=name
            visit(node['left_child']);visit(node['right_child'])
    for tree in result:visit(tree['tree_structure'])
    return result,used


def audit(stage):
    from lightgbm import Booster
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    m=json.loads((stage/'manifest.json').read_text())
    for name,digest in m['files'].items():assert sha(stage/name)==digest,name
    r=json.loads((stage/'pair/result.json').read_text())
    baseline,used=semantic_trees(Booster(model_file=str(stage/'pair/baseline-model.txt')).dump_model())
    pruned,used_pruned=semantic_trees(Booster(model_file=str(stage/'pair/pruned-model.txt')).dump_model())
    return dict(verified_files=len(m['files']),baseline_model_sha=sha(stage/'pair/baseline-model.txt'),
                pruned_model_sha=sha(stage/'pair/pruned-model.txt'),dropped=r['dropped'],
                trees=len(baseline),same_semantic_trees=baseline==pruned,
                same_used_features=used==used_pruned,used_feature_count=len(used),
                removed_features_used=sorted(used.intersection(r['dropped'])),
                semantic_tree_sha=hashlib.sha256(json.dumps(baseline,sort_keys=True).encode()).hexdigest(),
                new_model_fits=0,new_predictions=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    print(json.dumps(audit(a.stage),indent=2))
