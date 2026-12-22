import numpy as np
import pytest

from audit_transfer_export import verify_export


def test_ordered_export(tmp_path):
    results = tmp_path / 'results/session'
    scores = results / 'scores'
    preds = results / 'predictions/foo'
    evidence = tmp_path / 'evidence'
    for folder in (scores, preds, evidence):
        folder.mkdir(parents=True)
    (scores / 'results.csv').write_text('task,fold,seed,constraint,training_duration,auc\n'
                                        'sample,1,104732,1h8c,2,1\n')
    (preds / 'predictions.csv').write_text('no,yes,predictions,truth\n.8,.2,no,no\n.1,.9,yes,yes\n')
    np.savez(evidence / 'predictions.npz', primary=[[.8, .2], [.1, .9]])
    np.savez(evidence / 'combined.npz', p=[[.8, .2], [.1, .9]], idx=[0, 1])
    np.save(evidence / 'truth.npy', [0, 1])
    job = dict(task='sample', fold=1)
    loss = -np.log([.8, .9]).mean()
    report = dict(classes=2, export='combined', outer=dict(combined=dict(competition=0, logloss=loss)))
    assert verify_export(tmp_path, job, report)['rows'] == 2
    with pytest.raises(AssertionError):
        verify_export(tmp_path, dict(job, fold=0), report)
    np.save(evidence / 'truth.npy', [1, 0])
    with pytest.raises(AssertionError):
        verify_export(tmp_path, job, report)
