"""H59. Shared FEDOT booster fits, native and cross-fitted logistic heads."""
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

BASE = ('catboost', 'lgbm', 'xgboost')
SEED = 104729


def save(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, allow_nan=False, indent=1)


def valid(p, n, k):
    assert p.shape == (n, k) and np.isfinite(p).all()
    assert p.min() >= 0 and p.max() <= 1 and np.allclose(p.sum(1), 1, atol=1e-5)
    return p


def blocks(x, k):
    if k == 2:
        assert x.shape[1] == 3
        x = np.stack((1-x, x), axis=2)
    return [valid(p, len(x), k) for p in x.reshape(len(x), 3, k).transpose(1, 0, 2)]


def loss(y, p):
    if p.shape[1] == 2:
        return float(1-roc_auc_score(y, p[:, 1]))
    return float(-np.log(np.clip(p[np.arange(len(y)), y].astype(float), 1e-15, 1)).mean())


def select(y, probs):
    scores = [loss(y, p) for p in probs]
    return int(np.argmin(scores[:3])), int(np.argmin(scores)), scores


def weights(y, probs):
    # Fixed ten greedy additions with replacement. Original three parents only.
    counts = np.zeros(3, dtype=int)
    total = np.zeros_like(probs[0], dtype=float)
    individual = [loss(y, p) for p in probs]
    for i in range(10):
        j = min(range(3), key=lambda k: (loss(y, (total+probs[k])/(i+1)), individual[k]))
        counts[j] += 1
        total += probs[j]
    return counts/10


def head(x, coef, bias):
    z = x @ coef.T + bias
    if z.shape[1] == 1:
        return np.column_stack((expit(-z[:, 0]), expit(z[:, 0])))
    return softmax(z, axis=1)


def splits(y):
    return list(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(y)), y))


def assemble(y, parts):
    assert len(parts) == 3
    oof = np.empty((len(y), parts[0]['val'].shape[1]))
    alt = np.empty((len(y), parts[0]['alt'].shape[1]))
    seen = np.zeros(len(y), dtype=int)
    for (train, val), part in zip(splits(y), parts):
        assert np.array_equal(part['train'], train) and np.array_equal(part['idx'], val)
        assert not np.intersect1d(train, val).size
        seen[val] += 1
        oof[val], alt[val] = part['val'], part['alt']
    assert np.all(seen == 1)
    return oof, alt


def dataset(x, idx, y=None):
    from fedot.core.data.data import InputData
    frame = pd.DataFrame(x).iloc[idx].copy()
    frame.index = idx
    target = pd.Series(y[idx], index=idx, name='__h59_target__') if y is not None else None
    assert '__h59_target__' not in frame.columns
    categorical = [i for i, t in enumerate(frame.dtypes) if isinstance(t, pd.CategoricalDtype)]
    return InputData.from_dataframe(frame, target, categorical_idx=categorical or None)


def fit_pair(x, y, test, train, val, folder, tag, smoke=False):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    start = time.monotonic()
    full = val is None
    k = len(np.unique(y))
    assert np.array_equal(np.unique(y[train]), np.arange(k))
    parents = [PipelineNode(name) for name in BASE]
    if smoke:
        parents[0].parameters = {'num_trees': 12}
    root = PipelineNode('logit', nodes_from=parents)
    pipe = Pipeline(root)
    other = PipelineNode('lgbm')
    other.parameters = {'num_leaves': 15}
    alt = Pipeline(other)
    original = PipelineNode._input_from_parents
    captured = []

    def observe(node, input_data, parent_operation, **kw):
        merged = original(node, input_data, parent_operation, **kw)
        assert node is root and merged.supplementary_data.previous_operations == list(BASE)
        assert np.array_equal(merged.idx, input_data.idx)
        if parent_operation == 'fit':
            assert np.array_equal(merged.idx, train) and np.array_equal(merged.target.ravel(), y[train])
        captured.append((parent_operation, merged.features.copy()))
        return merged

    def predict(model, data):
        pred = model.predict(data, output_mode='full_probs')
        assert np.array_equal(pred.idx, data.idx)
        return valid(pred.predict, len(data.idx), k)

    set_random_seed(SEED)
    with patch.object(PipelineNode, '_input_from_parents', observe):
        pipe.fit(dataset(x, train, y), n_jobs=8, time_constraint=timedelta(seconds=324))
        assert np.array_equal(root.fitted_operation.classes_, np.arange(k))
        if not full:
            predict(pipe, dataset(x, val))
        native = predict(pipe, dataset(test, np.arange(len(test))))
    assert [a for a, _ in captured] == ['fit', 'predict'] + ([] if full else ['predict'])
    params = root.fitted_operation
    assert np.allclose(native, head(captured[-1][1], params.coef_, params.intercept_), atol=1e-6)
    for _, matrix in captured:
        blocks(matrix, k)
    set_random_seed(SEED)
    alt.fit(dataset(x, train, y), n_jobs=8, time_constraint=timedelta(seconds=324))
    assert other.parameters['num_leaves'] == 15
    part = dict(train=train, test=captured[-1][1])
    if full:
        part.update(insample=captured[0][1], native=native, coef=params.coef_, bias=params.intercept_,
                    alt=predict(alt, dataset(test, np.arange(len(test)))))
    else:
        part.update(idx=val, val=captured[1][1], alt=predict(alt, dataset(x, val)))
    np.savez(folder/f'{tag}.npz', **part)
    save(folder/f'{tag}.json', dict(seconds=time.monotonic()-start, graph=root.descriptive_id,
                                    alternative=other.descriptive_id, rows=len(train), jobs=8))
    return part, clone(params)


def predictions(y, parts, full, coef, bias):
    k = len(np.unique(y))
    oof, alt = assemble(y, parts)
    features = blocks(oof, k)
    a, b, scores = select(y, features+[valid(alt, len(y), k)])
    w = weights(y, features)
    raw = blocks(full['test'], k)
    bag = np.mean([p['test'] for p in parts], axis=0)
    native = head(full['test'], full['coef'], full['bias'])
    assert np.allclose(native, full['native'], atol=1e-6)
    assert np.array_equal(full['train'], np.arange(len(y)))
    p = dict(A=raw[a], B=(raw+[full['alt']])[b], C=full['native'],
             D=head(full['test'], coef, bias), D_bag=head(bag, coef, bias),
             D_weighted=sum(v*p for v, p in zip(w, blocks(bag, k))))
    for key, prob in zip(BASE+('lgbm15',), raw+[full['alt']]):
        p[key] = prob
    for prob in p.values():
        valid(prob, len(full['test']), k)
    detail = dict(a=a, b=b, scores=scores, weights=w.tolist(),
                  in_sample=[loss(y, p) for p in blocks(full['insample'], k)])
    return p, detail


def experiment(x, y, test, folder, smoke=False):
    start = time.monotonic()
    assert np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    parts = []
    with threadpool_limits(limits=8):
        for i, (train, val) in enumerate(splits(y)):
            part, _ = fit_pair(x, y, test, train, val, folder, str(i), smoke)
            parts.append(part)
            gc.collect()
        full, model = fit_pair(x, y, test, np.arange(len(y)), None, folder, 'all', smoke)
        oof, _ = assemble(y, parts)
        model.fit(oof, y)
        np.savez(folder/'head.npz', coef=model.coef_, bias=model.intercept_)
        p, detail = predictions(y, parts, full, model.coef_, model.intercept_)
        assert np.allclose(p['D'], model.predict_proba(full['test']), atol=1e-6)
    np.savez(folder/'predictions.npz', **p)
    save(folder/'selection.json', detail)
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    return p['D'], elapsed


def audit(folder):
    def read(name):
        with np.load(folder/f'{name}.npz') as f:
            return dict(f)
    y = np.load(folder/'train.npy')
    h = read('head')
    p, detail = predictions(y, [read(i) for i in range(3)], read('all'), **h)
    saved = read('predictions')
    assert p.keys() == saved.keys()
    for key in p:
        np.testing.assert_allclose(p[key], saved[key], rtol=1e-7, atol=1e-8)
    recorded = json.loads((folder/'selection.json').read_text())
    assert detail == recorded
    truth = np.load(folder/'truth.npy')
    assert len(truth) == len(p['D']) and np.array_equal(np.unique(y), np.arange(p['D'].shape[1]))
    scores = {key: loss(truth, prob) for key, prob in saved.items()}
    return dict(metric='1-auc' if p['D'].shape[1] == 2 else 'logloss', scores=scores,
                n=len(y), test=len(truth), selection=recorded)


def run(dataset, config):
    from frameworks.shared.callee import result
    assert int(config.seed) == SEED and config.cores == 8 and config.max_runtime_seconds == 3600
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder = Path(config.framework_params['_capacity_dir'])
    y = np.asarray(dataset.train.y).ravel().astype(int)
    p, secs = experiment(dataset.train.X, y, dataset.test.X, folder)
    # Only the sealed predictions above can reach the evaluation labels.
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=4,
                  training_duration=secs, predict_duration=0.)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
