"""H121. Validate two frozen stopping models before the only missing action."""
from datetime import timedelta
import gzip
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from leaf_schedule import fingerprint
from stack_capacity import dataset, save, valid

# LightGBM 4.7.0 meta.h kEpsilon and multiclass_metric.hpp MultiLoglossMetric.
EPS = float(np.float32(1e-15))


def read(path):
    return json.loads(path.read_text())


def losses(values):
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    return dict(raw=float(-np.log(values).mean()) if values.min() > 0 else None,
                clipped=float(-np.log(np.maximum(values, EPS)).mean()),
                below=int(np.sum(values < EPS)))


def replay(x, y, folder, first, second, seed):
    from fedot.core.data.data_split import train_test_data_setup
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        convert_to_dataframe,
    )
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import Booster

    set_random_seed(seed)
    initial = read(first/'initial.json')
    proposal = read(second/'proposal.json')
    assert np.array_equal(y, np.load(first/'train.npy'))
    pipe = Pipeline(PipelineNode('lgbm'))
    data = pipe._preprocess(dataset(x, np.arange(len(y)), y)).get_not_encoded_data()
    a, b = train_test_data_setup(data)
    ax, ay = convert_to_dataframe(a, True)
    vx, vy = convert_to_dataframe(b, True)
    hashes = [fingerprint(ax, ay), fingerprint(vx, vy)]
    save(folder/'split.json', hashes)
    assert initial['split'] == proposal['split'] == hashes
    labels = np.asarray(vy, dtype=int).ravel()
    k = len(np.unique(y))
    history = initial['curve']['valid_0']['multi_logloss']
    assert len(history)+1 == initial['rounds']
    evidence = {}
    endpoints = {}
    for name, path, rec in [('initial', first, initial), ('proposal', second, proposal)]:
        with gzip.open(path/f'{name}.txt.gz', 'rt', encoding='utf8') as stream:
            booster = Booster(model_str=stream.read())
        assert booster.current_iteration() == rec['rounds']
        for steps in ([len(history), rec['rounds']] if name == 'initial' else [rec['rounds']]):
            key = name if steps == rec['rounds'] else 'previous'
            p = valid(booster.predict(vx, num_iteration=steps, num_threads=8), len(vy), k)
            endpoints[key] = p[np.arange(len(vy)), labels]
            evidence[key] = losses(endpoints[key])
            del p
        del booster
    np.savez(folder/'holdout.npz', y=labels, **endpoints)
    save(folder/'validation.json', evidence)
    assert abs(evidence['previous']['clipped']-history[-1]) <= 1e-8
    assert abs(evidence['proposal']['clipped']-proposal['score']) <= 1e-8
    if proposal['score'] < evidence['initial']['clipped']:
        return .075, proposal['rounds']
    return .1, initial['rounds']


def experiment(x, y, test, folder, first, second, seed):
    from fedot.api.experimental.adaptive_lightgbm import leaf_limit
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    prior = sum(read(p.parent/'process.json')['seconds'] for p in (first, second))
    with threadpool_limits(limits=8):
        rate, horizon = replay(x, y, folder, first, second, seed)
        save(folder/'choice.json', dict(rate=rate, horizon=horizon, prior=prior, seed=seed))
        k = len(np.unique(y))
        set_random_seed(seed)
        node = PipelineNode('lgbm')
        params = dict(num_leaves=leaf_limit(len(y)), learning_rate=rate, n_estimators=horizon,
                      bagging_freq=1, bagging_fraction=.85, use_eval_set=False)
        if k >= 100:
            params['fit_time_limit'] = 81.
        node.parameters = params
        pipe = Pipeline(node)
        train = dataset(x, np.arange(len(y)), y)
        assert 3240-prior-(time.monotonic()-start) >= 324
        original = LGBMClassifier.fit
        calls = []

        def observe(model, X, y, **kwargs):
            assert not kwargs.get('eval_set') and not calls
            calls.append(fingerprint(X, y))
            return original(model, X, y, **kwargs)

        with patch.object(LGBMClassifier, 'fit', observe):
            t = time.monotonic()
            pipe.fit(train, n_jobs=8, time_constraint=timedelta(seconds=324))
            elapsed = time.monotonic()-t
        assert elapsed <= 324 and len(calls) == 1 and calls[0][0] == len(y)
        model = node.fitted_operation.model
        assert not model.evals_result_ and np.array_equal(model.classes_, np.arange(k))
        with gzip.open(folder/'refit.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))
        save(folder/'refit.json', dict(calls=calls, params=params, rounds=model.booster_.current_iteration(),
                                      seconds=elapsed))
        trained = time.monotonic()-start
        assert trained+prior <= 3240
        when = time.monotonic()
        idx = np.arange(len(test))
        out = pipe.predict(dataset(test, idx), output_mode='full_probs')
        assert np.array_equal(out.idx, idx)
        p = valid(out.predict, len(idx), k)
        np.savez(folder/'predictions.npz', primary=p, idx=idx)
        prediction = time.monotonic()-when
        save(folder/'duration.json', dict(train=trained, predict=prediction))
        return p, trained, prediction


def run(dataset, config):
    from frameworks.shared.callee import result
    assert config.cores == 8 and config.max_runtime_seconds == 3600
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder, first, second = [Path(config.framework_params[key])
                             for key in ('_capacity_dir', '_prior_pilot', '_second_pilot')]
    p, trained, prediction = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                                        dataset.test.X, folder, first, second, int(config.seed))
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=trained, predict_duration=prediction)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
