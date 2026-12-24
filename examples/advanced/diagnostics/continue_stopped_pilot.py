"""H119. Complete missing H106 actions using the exact frozen first booster."""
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


def score(p, labels):
    truth = np.asarray(labels, dtype=int).ravel()
    selected = p[np.arange(len(truth)), truth]
    assert np.isfinite(selected).all() and np.min(selected) > 0
    return float(-np.log(selected).mean())


def experiment(x, y, test, folder, seed, old):
    from fedot.api.experimental.adaptive_lightgbm import _pilot, leaf_limit, proposed_rate, should_compare
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import Booster, LGBMClassifier

    start = time.monotonic()
    prior = json.loads((old.parent/'process.json').read_text())['seconds']
    assert np.array_equal(np.load(old/'train.npy'), y)
    k = len(np.unique(y))
    first = json.loads((old/'initial.json').read_text())
    it = first['rounds']
    key = 'multi_logloss' if k > 2 else 'binary_logloss'
    log = first['curve']['valid_0'][key]
    assert len(log)+1 == it and 2 <= it <= 100 and np.isfinite(log).all()
    rate = proposed_rate(len(y), k)
    assert should_compare(rate, it)
    original = LGBMClassifier.fit
    calls, validation = [], []
    inputs = dataset(x, np.arange(len(y)), y)

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        calls.append([fingerprint(X, y), fingerprint(*ev[0]) if ev else [0, None]])
        if ev:
            assert len(ev) == 1 and calls[-1] == first['split']
            validation.append(ev[0])
        return original(model, X, y, **kwargs)

    def fit(name, step, horizon=None):
        set_random_seed(seed)
        cap = min(324., 3240-prior-(time.monotonic()-start))
        assert cap > 0
        node = PipelineNode('lgbm')
        params = dict(num_leaves=leaf_limit(len(y)), bagging_freq=1, bagging_fraction=.85,
                      learning_rate=step, n_estimators=horizon or 100, use_eval_set=horizon is None)
        if k >= 100:
            params['fit_time_limit'] = .25*cap
        node.parameters = params
        pipe = Pipeline(node)
        t = time.monotonic()
        with patch.object(LGBMClassifier, 'fit', observe):
            pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=cap))
        elapsed = time.monotonic()-t
        assert elapsed <= cap
        model = pipe.root_node.fitted_operation.model
        assert np.array_equal(model.classes_, np.arange(k))
        with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))
        meta = dict(split=calls[-1], rounds=model.booster_.current_iteration(), cap=cap,
                    seconds=elapsed, params=params, curve=model.evals_result_)
        if horizon is None:
            decision = _pilot(model, step, k)
            meta.update(score=decision.loss, evaluated=decision.evaluated)
        else:
            assert not model.evals_result_ and 1 <= meta['rounds'] <= horizon
        save(folder/f'{name}.json', meta)
        return pipe, meta

    with threadpool_limits(limits=8):
        proposal, second = fit('proposal', rate)
        (vx, vy), = validation
        assert len(calls) == 1
        with gzip.open(old/'initial.txt.gz', 'rt', encoding='utf8') as stream:
            booster = Booster(model_str=stream.read())
        assert booster.current_iteration() == it
        # The previous round is known. Check replay before using the missing endpoint.
        previous = score(booster.predict(vx, num_iteration=it-1, num_threads=8), vy)
        assert abs(previous-log[-1]) <= 1e-8
        values = {}
        np.save(folder/'validation-y.npy', np.asarray(vy, dtype=int).ravel())
        for name, model in [('initial', booster), ('proposal', proposal.root_node.fitted_operation.model.booster_)]:
            p = valid(model.predict(vx, num_iteration=-1, num_threads=8), len(vy), k)
            np.save(folder/f'{name}-validation.npy', p)
            values[name] = score(p, vy)
            del p
        assert abs(values['proposal']-second['score']) <= 1e-8
        step, horizon = (rate, second['rounds']) if second['score'] < values['initial'] else (.1, it)
        save(folder/'selection.json', dict(seed=seed, rate=step, horizon=horizon, losses=values,
                                          previous=previous, prior_process=prior))
        del proposal, booster, model
        pipe, final = fit('refit', step, horizon)
        assert len(calls) == 2 and final['split'][0][0] == len(y) and final['split'][1] == [0, None]
        trained = time.monotonic()-start
        assert prior+trained <= 3240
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
    folder = Path(config.framework_params['_capacity_dir'])
    path = Path(config.framework_params['_prior_pilot'])
    p, trained, prediction = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                                        dataset.test.X, folder, int(config.seed), path)
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=trained, predict_duration=prediction)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
