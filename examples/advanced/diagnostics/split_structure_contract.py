"""H33: post-fit LightGBM structural diagnostic, never a pre-fit rejection rule.

Only stdlib and retained JSON tree dumps. No model or prediction execution.
"""
import argparse
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify_dump(dump, completed):
    """Report observed structure only; constant predictions imply nothing here."""
    require(completed is True, 'Incomplete fit cannot be classified as no-split')
    trees=dump.get('tree_info')
    require(isinstance(trees,list) and bool(trees), 'Missing trees')
    counts=[]
    for index,tree in enumerate(trees):
        require(tree.get('tree_index')==index, 'Invalid tree order')
        stack=[tree.get('tree_structure')];leaves=0;splits=0;leaf_ids=[];split_ids=[]
        while stack:
            node=stack.pop();require(isinstance(node,dict), 'Missing node')
            if 'split_index' in node:
                require('leaf_value' not in node, 'Ambiguous split/leaf node')
                require(type(node['split_index']) is int and node['split_index']>=0, 'Invalid split index')
                require(type(node.get('split_feature')) is int and node['split_feature']>=0, 'Invalid split feature')
                require(isinstance(node.get('split_gain'),(int,float)) and math.isfinite(node['split_gain']) and node['split_gain']>=0, 'Invalid split gain')
                split_ids.append(node['split_index']);splits+=1
                require('left_child' in node and 'right_child' in node, 'Missing branch')
                stack.extend([node['left_child'],node['right_child']])
            else:
                require('left_child' not in node and 'right_child' not in node, 'Unmarked split')
                value=node.get('leaf_value')
                require(type(value) in (int,float) and math.isfinite(value), 'Invalid leaf value')
                require(type(node.get('leaf_count')) is int and node['leaf_count']>=0, 'Invalid leaf count')
                if 'leaf_index' in node:leaf_ids.append(node['leaf_index'])
                leaves+=1
        require(type(tree.get('num_leaves')) is int and leaves==tree['num_leaves'], 'Leaf header mismatch')
        require(splits==leaves-1, 'Not a full binary tree')
        require(sorted(split_ids)==list(range(splits)), 'Invalid split lineage')
        require((not splits and leaf_ids in ([],[0])) or sorted(leaf_ids)==list(range(leaves)), 'Invalid leaf lineage')
        counts.append(dict(leaves=leaves,splits=splits))
    total=sum(c['splits'] for c in counts)
    return dict(status='completed_no_splits' if total==0 else 'completed_with_splits',
                tree_count=len(trees),split_count=total,tree_counts=counts,
                action='diagnostic_only_keep_existing_fitness')


def verify(stage):
    files=json.loads((stage/'manifest.json').read_text())['files']
    for name,digest in files.items():
        path=stage/name
        require(path.resolve().is_relative_to(stage.resolve()), 'Escaping manifest')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==digest, 'Hash mismatch: '+name)
    return len(files)


def analyze(stage):
    records=[]
    for case in ['h30','h31','h32']:
        base=stage/'evidence'/case;result=json.loads((base/'result.json').read_text())
        require(result['valid'] is True and result['fit_count']==3, 'Incomplete CV')
        require(json.loads((base/'process.json').read_text())['exit_code']==0, 'Failed historical process')
        for fold in range(3):
            fit=json.loads((base/f'fit-{fold}.json').read_text())
            require(fit['fold']==fold and fit['seconds']>0, 'Invalid historical fit')
            report=classify_dump(fit['dump'],completed=True)
            require([c['leaves'] for c in report['tree_counts']]==fit['leaves'], 'Recorded leaf count differs')
            records.append(dict(case=case,fold=fold,classification=report))
    return dict(records=records,new_model_fits=0,new_predict_calls=0,
                scope='Retained completed model structure only; no inference from uniform probabilities or pre-fit row bounds')


def audit(stage):
    count=verify(stage);saved=json.loads((stage/'result.json').read_text())
    require(saved==analyze(stage), 'Diagnostic result mismatch')
    observed=[]
    # Independent recursive structural count, without trusting leaf metadata.
    def split_count(node):
        if 'left_child' not in node and 'right_child' not in node:return 0
        return 1+split_count(node['left_child'])+split_count(node['right_child'])
    for record in saved['records']:
        path=stage/'evidence'/record['case']/f'fit-{record["fold"]}.json'
        dump=json.loads(path.read_text())['dump'];counts=[split_count(t['tree_structure']) for t in dump['tree_info']]
        require(sum(counts)==record['classification']['split_count'], 'Independent split count mismatch')
        expected='completed_no_splits' if record['case']=='h32' else 'completed_with_splits'
        require(record['classification']['status']==expected, 'Prospective classification gate failed')
        observed.append(dict(case=record['case'],fold=record['fold'],status=expected,split_count=sum(counts)))
    require(len(observed)==9, 'Missing historical model')
    return dict(mechanism_passed=True,verified_files=count,models=observed,new_model_fits=0,
                new_predict_calls=0,policy_changed=False)


class NoModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'fedot','golem','lightgbm','catboost','sklearn','numpy'}:
            raise AssertionError('Forbidden model/data import: '+fullname)


def save(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def suite(stage):
    verify(stage);start=time.monotonic()
    save(stage/'STARTED',dict(pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    save(stage/'result.json',analyze(stage));report=audit(stage)
    report['stage_seconds']=time.monotonic()-start;require(report['stage_seconds']<=30,'Stage cap exceeded')
    save(stage/'independent-audit.json',report)
    save(stage/'COMPLETE',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    sys.meta_path.insert(0,NoModelImports())
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['suite','audit']);p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    if a.mode=='audit':print(json.dumps(audit(a.stage),indent=2))
    else:
        try:suite(a.stage)
        except BaseException as error:save(a.stage/'FAILED',dict(error=repr(error)));raise
