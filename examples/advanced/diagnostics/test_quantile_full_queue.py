import csv
from pathlib import Path
import pytest
from examples.advanced.diagnostics.run_quantile_full_benchmark import jobs,command,HOSTS,validate


def test_complete_disjoint_paired_shards_and_fixed_transport():
    plan=dict(tasks=[dict(name=f'task{i}',suite='small') for i in range(39)],folds=list(range(10)))
    alljobs=[j for h in HOSTS for j in jobs(plan,h)]
    assert len(alljobs)==len({(j['task'],j['fold'],j['side']) for j in alljobs})==780
    for h in HOSTS:
        q=jobs(plan,h)
        for i in range(0,len(q),2):
            a,b=q[i:i+2];assert a['task']==b['task'] and a['fold']==b['fold'] and a['seed']==b['seed']
            assert {a['side'],b['side']}=={'baseline','candidate'}
    args=command(Path('/root'),Path('/stage'),Path('/stage/job'),alljobs[0])
    assert '--extra=f._portfolio=false' in args and '--extra=f._paid_allrow_tuning=false' in args
    assert '--extra=f.n_jobs=8' in args and '--extra=f.with_tuning=true' in args


def test_zero_exit_is_not_valid_without_scores(tmp_path):
    with pytest.raises(ValueError):validate(tmp_path)
    d=tmp_path/'results/session/scores';d.mkdir(parents=True)
    with (d/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['info','result','duration','training_duration']);w.writeheader()
        w.writerow(dict(info='model failed',result='',duration='1',training_duration='0'))
    with pytest.raises(ValueError):validate(tmp_path)
