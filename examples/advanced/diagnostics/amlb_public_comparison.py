"""Descriptive paired analysis of pinned raw AMLB 2023Q2; no model selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FRAMEWORKS = ['AutoGluon_benchmark', 'AutoGluon_hq', 'lightautoml']
KEY = ['framework', 'constraint', 'id', 'fold']


def analyse(raw):
    data = raw[raw.framework.isin(FRAMEWORKS)].copy()
    dup = data.duplicated(KEY, keep=False)
    duplicates = json.loads(data.loc[dup, KEY + ['utc', 'result']].to_json(orient='records'))
    # Exclude every ambiguous key, even when scores agree. Never select best/latest.
    clean = data.loc[~dup].copy()
    coverage = []
    for keys, group in data.groupby(['framework', 'version', 'constraint', 'type']):
        unique = group.loc[~group.duplicated(KEY, keep=False)]
        finite = np.isfinite(pd.to_numeric(unique.result, errors='coerce'))
        coverage.append(dict(zip(['framework', 'version', 'constraint', 'type'], keys),
                             raw_rows=len(group), duplicate_rows=len(group)-len(unique),
                             unambiguous_rows=len(unique), finite_results=int(finite.sum()),
                             unavailable_results=int((~finite).sum()), tasks=unique.id.nunique()))
    comparisons = []
    task_records = []
    for budget in ['1h8c_gp3', '4h8c_gp3']:
        for kind, metric in [('multiclass', 'logloss'), ('binary', 'auc'), ('regression', 'rmse')]:
            cohort = clean[(clean.constraint == budget) & (clean.type == kind)]
            for framework in FRAMEWORKS[:2]:
                left = cohort[cohort.framework == framework]
                right = cohort[cohort.framework == 'lightautoml']
                pair = left.merge(right, on=['id', 'fold'], suffixes=('_ag', '_lama'), validate='one_to_one')
                valid = np.isfinite(pair.result_ag) & np.isfinite(pair.result_lama)
                valid &= np.isfinite(pair[metric+'_ag']) & np.isfinite(pair[metric+'_lama'])
                pair = pair.loc[valid].copy()
                # Public result uses higher-is-better sign; independently check the metric.
                sign = 1 if metric == 'auc' else -1
                for side in ['ag', 'lama']:
                    assert np.allclose(pair['result_'+side], sign*pair[metric+'_'+side], atol=1e-5, rtol=1e-4)
                task = pair.groupby('id')[[metric+'_ag', metric+'_lama']].mean()
                delta = sign*(task[metric+'_ag']-task[metric+'_lama'])
                win, tie = delta > 1e-8, delta.abs() <= 1e-8
                row = dict(framework=framework, constraint=budget, type=kind, metric=metric,
                           paired_folds=len(pair), tasks=len(task), wins=int(win.sum()),
                           ties=int(tie.sum()), losses=int((~win & ~tie).sum()),
                           complete_ten_fold_tasks=int((pair.groupby('id').size()==10).sum()))
                row['median_task_auc_delta' if metric == 'auc' else 'median_task_loss_ratio_ag_over_lama'] = float(
                    (task[metric+'_ag']-task[metric+'_lama']).median() if metric == 'auc'
                    else (task[metric+'_ag']/task[metric+'_lama'].replace(0, np.nan)).median())
                for field in ['training_duration', 'predict_duration']:
                    ok = (np.isfinite(pair[field+'_ag']) & np.isfinite(pair[field+'_lama']) &
                          (pair[field+'_ag']>0) & (pair[field+'_lama']>0))
                    durations = pair.loc[ok].groupby('id')[[field+'_ag', field+'_lama']].mean()
                    row[field+'_median_task_ratio'] = float((durations[field+'_ag']/durations[field+'_lama']).median())
                    row[field+'_paired_folds'] = int(ok.sum())
                for task_id, values in task.iterrows():
                    task_records.append(dict(framework=framework, constraint=budget, type=kind, id=task_id,
                                             ag=float(values.iloc[0]), lama=float(values.iloc[1]),
                                             folds=int((pair.id==task_id).sum())))
                comparisons.append(row)
    return dict(duplicate_policy='exclude all rows for duplicated framework/constraint/task/fold keys',
                coverage=coverage, duplicate_rows=duplicates, comparisons=comparisons, task_means=task_records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('csv', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); result = analyse(pd.read_csv(a.csv))
    result['source_sha256'] = hashlib.sha256(a.csv.read_bytes()).hexdigest()
    result['source_commit'] = '43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0'
    payload = json.dumps(result, indent=2, allow_nan=False)
    with a.output.open('x', encoding='utf8') as f: f.write(payload)
