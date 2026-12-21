"""H66. Isolated small-multiclass Hessian intervention vs the frozen H63 native model."""
from datetime import timedelta
import gzip
import json
import os
from pathlib import Path
import re
from statistics import median
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from leaf_schedule import SEED, fingerprint, inspect_model
from stack_capacity import dataset, loss, save, valid

PARAMS = {'min_child_weight': .1}


def canonical(text):
    return float(re.search(r'^\[min_sum_hessian_in_leaf: (.+?)\]$', text, re.M).group(1))


def fit_candidate(x, y, test, folder, deadline):
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    name = 'candidate'
    start = time.monotonic()
    set_random_seed(SEED)
    node = PipelineNode('lgbm')
    node.parameters = PARAMS.copy()
    pipe = Pipeline(node)
    inputs = dataset(x, np.arange(len(y)), y)
    original = LGBMClassifier.fit
    calls = []

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        assert len(ev) <= 1
        calls.append([fingerprint(X, y), fingerprint(*ev[0]) if ev else [0, None]])
        return original(model, X, y, **kwargs)

    cap = min(324., deadline-time.monotonic())
    if cap < 1:
        raise TimeoutError('No remaining H66 fit time')
    with patch.object(LGBMClassifier, 'fit', observe):
        pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=cap))
    split, = calls
    fitted = node.fitted_operation.model
    assert np.array_equal(fitted.classes_, np.unique(y))
    booster = fitted.booster_
    text = booster.model_to_string(num_iteration=-1)
    inspect_model(text, {}, split[0][0], booster.current_iteration(), len(fitted.classes_))
    assert canonical(text) == .1
    with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as out:
        out.write(text)
    del text
    curve = {k: {m: list(map(float, v)) for m, v in metrics.items()}
             for k, metrics in fitted.evals_result_.items()}
    save(folder/f'{name}-curve.json', curve)
    idx = np.arange(len(test))
    output = pipe.predict(dataset(test, idx), output_mode='full_probs')
    assert np.array_equal(output.idx, idx)
    p = valid(output.predict, len(idx), len(np.unique(y)))
    np.savez(folder/f'{name}.npz', idx=idx, p=p)
    save(folder/f'{name}.json', dict(name=name, seed=SEED, split=split, graph=node.descriptive_id,
                                    params=PARAMS, classes=fitted.classes_.tolist(), cap=cap,
                                    rounds=booster.current_iteration(), seconds=time.monotonic()-start))
    return p


def experiment(x, y, test, folder):
    start = time.monotonic()
    assert 0 < len(y) <= 5000 and len(np.unique(y)) > 2
    assert np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
    np.save(folder/'train.npy', y)
    with threadpool_limits(limits=8):
        primary = fit_candidate(x, y, test, folder, start+3240)
    np.savez(folder/'predictions.npz', primary=primary)
    elapsed = time.monotonic()-start
    assert elapsed <= 3240
    save(folder/'duration.json', dict(seconds=elapsed))
    return primary, elapsed


def weights(text):
    """A necessary aggregate mass check only, ignoring constant-tree sentinels."""
    counts = [int(x) for x in re.findall(r'^num_leaves=(\d+)$', text, re.M)]
    totals = [sum(map(float, s.split())) for s in re.findall(r'^leaf_weight=(.*)$', text, re.M)]
    assert len(totals) == len(counts)
    threshold = canonical(text)
    shallow = [(v, n) for v, n in zip(totals, counts) if 1 < n < 31]
    bound = sum(v/threshold + .001 < n+1 for v, n in shallow)
    return counts, dict(threshold=threshold, shallow=len(shallow), insufficient_mass=bound)


def audit(folder, reference):
    y = np.load(folder/'train.npy')
    truth = np.load(folder/'truth.npy')
    k = len(np.unique(y))
    assert 2 < k <= len(y) <= 5000 and np.isin(truth, np.arange(k)).all()
    assert np.array_equal(y, np.load(reference/'train.npy'))
    assert np.array_equal(truth, np.load(reference/'truth.npy'))
    elapsed = json.loads((folder/'duration.json').read_text())['seconds']
    assert 0 < elapsed <= 3240
    rows, counts = {}, {}
    for arm, path in [('native', reference), ('candidate', folder)]:
        rec = json.loads((path/f'{arm}.json').read_text())
        assert rec['name'] == arm and rec['seed'] == SEED
        assert rec['classes'] == list(range(k)) and 0 < rec['cap'] <= 324
        assert rec['params'] == ({} if arm == 'native' else PARAMS)
        fit, ev = rec['split']
        assert fit[0]+ev[0] == len(y) and ev[0] > 0
        with gzip.open(path/f'{arm}.txt.gz', 'rt', encoding='utf8') as model:
            text = model.read()
        params, info = inspect_model(text, {}, fit[0], rec['rounds'], k)
        counts[arm], weight = weights(text)
        assert len(counts[arm]) == info['trees']
        assert weight['threshold'] == (1. if arm == 'native' else .1)
        params.pop('min_sum_hessian_in_leaf')
        if arm == 'native':
            control = params, rec['split']
        else:
            assert control == (params, rec['split']) and 0 < rec['seconds'] <= elapsed
        curve = json.loads((path/f'{arm}-curve.json').read_text())['valid_0']['multi_logloss']
        assert rec['rounds'] <= len(curve) <= 100 and np.isfinite(curve).all()
        with np.load(path/f'{arm}.npz') as data:
            assert np.array_equal(data['idx'], np.arange(len(truth)))
            p = valid(data['p'], len(truth), k)
            if arm == 'candidate':
                with np.load(folder/'predictions.npz') as exported:
                    assert np.array_equal(p, exported['primary'])
        rows[arm] = dict(rounds=rec['rounds'], internal=curve[rec['rounds']-1],
                         outer=loss(truth, p), **weight)
    common = min(map(len, counts.values()))
    for arm in rows:
        rows[arm]['prefix_median'] = median(counts[arm][:common])
    return dict(models=rows, matched_rounds=common//k, train_rows=len(y))



def run(dataset, config):
    from frameworks.shared.callee import result
    assert config.cores == 8 and config.max_runtime_seconds == 3600 and int(config.seed) == SEED
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder = Path(config.framework_params['_capacity_dir'])
    p, elapsed = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                            dataset.test.X, folder)
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=elapsed, predict_duration=0.)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
