import numpy as np
import pandas as pd
from examples.advanced.diagnostics.amlb_public_comparison import analyse


def test_exclude_duplicates_missing_and_task_balance():
    rows = []
    for kind, metric in [('multiclass', 'logloss'), ('binary', 'auc'), ('regression', 'rmse')]:
        for budget in ['1h8c_gp3', '4h8c_gp3']:
            for framework in ['AutoGluon_benchmark', 'AutoGluon_hq', 'lightautoml']:
                for task, folds in [('a', 3), ('b', 1), ('duplicate', 1), ('missing', 1)]:
                    for fold in range(folds):
                        value = .4 if framework == 'lightautoml' else (.3 if task == 'a' else .6)
                        row = dict(id=kind+task, fold=fold, framework=framework, version='test', constraint=budget,
                                   type=kind, utc='test', result=(value if metric=='auc' else -value),
                                   training_duration=2, predict_duration=1, auc=value, logloss=value, rmse=value)
                        if task == 'missing' and framework=='lightautoml': row['result']=np.nan
                        rows.append(row)
                        if task=='duplicate' and framework!='lightautoml': rows.append(dict(row, result=999))
    out = analyse(pd.DataFrame(rows))
    for row in out['comparisons']:
        assert row['tasks']==2 and row['paired_folds']==4
        assert row['wins']==1 and row['losses']==1 and row['ties']==0
        if row['metric']!='auc': assert np.isclose(row['median_task_loss_ratio_ag_over_lama'], 1.125)
    assert len(out['duplicate_rows'])==24
