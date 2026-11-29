"""Independent stdlib recomputation of public AMLB paired/task aggregates."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def audit(csv_path, report_path):
    report=json.loads(report_path.read_text()); rows=list(csv.DictReader(csv_path.open(encoding='utf8')))
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest()==report['source_sha256']
    def key(r): return tuple(r[c] for c in ['framework','constraint','id','fold'])
    counts=Counter(key(r) for r in rows)
    index={key(r):r for r in rows if counts[key(r)]==1}
    def number(r,k):
        try: return float(r[k])
        except (ValueError,TypeError): return float('nan')
    checks=[]
    for c in report['comparisons']:
        tasks=defaultdict(list)
        for k,left in index.items():
            if k[0]!=c['framework'] or k[1]!=c['constraint'] or left['type']!=c['type']: continue
            right=index.get(('lightautoml',*k[1:]))
            if right is None: continue
            if all(math.isfinite(number(r,f)) for r in [left,right] for f in ['result',c['metric']]):
                tasks[k[2]].append((left,right))
        assert len(tasks)==c['tasks'] and sum(map(len,tasks.values()))==c['paired_folds']
        def summaries(groups):
            a=[(mean(number(l,c['metric']) for l,r in g),mean(number(r,c['metric']) for l,r in g)) for g in groups]
            delta=[(x-y)*(1 if c['metric']=='auc' else -1) for x,y in a]
            return dict(tasks=len(a),wins=sum(d>1e-8 for d in delta),ties=sum(abs(d)<=1e-8 for d in delta),
                        losses=sum(d < -1e-8 for d in delta),median=median([x-y if c['metric']=='auc' else x/y for x,y in a])) if a else None
        calculated=summaries(tasks.values())
        for name in ['wins','ties','losses']: assert calculated[name]==c[name]
        field='median_task_auc_delta' if c['metric']=='auc' else 'median_task_loss_ratio_ag_over_lama'
        assert math.isclose(calculated['median'],c[field],rel_tol=1e-10,abs_tol=1e-12)
        for field in ['training_duration','predict_duration']:
            ratios=[];n=0
            for group in tasks.values():
                valid=[(number(l,field),number(r,field)) for l,r in group if all(math.isfinite(number(t,field)) and number(t,field)>0 for t in [l,r])]
                n+=len(valid)
                if valid: ratios.append(mean(x for x,y in valid)/mean(y for x,y in valid))
            assert n==c[field+'_paired_folds'] and math.isclose(median(ratios),c[field+'_median_task_ratio'],rel_tol=1e-10)
        complete=summaries(g for g in tasks.values() if len(g)==10)
        assert (complete['tasks'] if complete else 0)==c['complete_ten_fold_tasks']
        checks.append(dict(framework=c['framework'],constraint=c['constraint'],type=c['type'],complete_ten_fold_sensitivity=complete))
    for c in report['coverage']:
        group=[r for r in rows if all(r[k]==c[k] for k in ['framework','version','constraint','type'])]
        unique=[r for r in group if counts[key(r)]==1]
        assert len(group)==c['raw_rows'] and len(group)-len(unique)==c['duplicate_rows']
        assert sum(math.isfinite(number(r,'result')) for r in unique)==c['finite_results']
    return dict(passed=True,implementation='stdlib csv/Counter/statistics, independently reconstructed pairing',
                source_sha256=report['source_sha256'],report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),checks=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('report',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();result=audit(a.csv,a.report)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
