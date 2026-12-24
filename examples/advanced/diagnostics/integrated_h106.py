"""H116. Observe the actual single-node FEDOT fits inside an AMLB child."""
from datetime import timedelta
import gzip
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from leaf_schedule import fingerprint
from stack_capacity import dataset, save, valid


def train(x, y, folder, candidate, seed):
    from fedot.api.experimental.adaptive_lightgbm import fit_adaptive_lightgbm
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import LGBMClassifier

    start = time.monotonic()
    k = len(np.unique(y))
    assert np.array_equal(np.unique(y), np.arange(k)) and len(x) == len(y)
    np.save(folder/'train.npy', y)
    inputs = dataset(x, np.arange(len(y)), y)
    calls, timings, order = [], [], []
    original = LGBMClassifier.fit
    fit = Pipeline.fit

    def observe(model, X, y, **kwargs):
        ev = kwargs.get('eval_set') or []
        assert len(ev) <= 1
        calls.append([fingerprint(X, y), fingerprint(*ev[0]) if ev else [0, None]])
        return original(model, X, y, **kwargs)

    def timed(pipe, *args, **kwargs):
        t = time.monotonic()
        result = fit(pipe, *args, **kwargs)
        timings.append([kwargs['time_constraint'].total_seconds(), time.monotonic()-t])
        return result

    def record(name, pipe):
        model = pipe.root_node.fitted_operation.model
        assert np.array_equal(model.classes_, np.arange(k))
        order.append(name)
        assert len(order) == len(calls) == len(timings)
        with gzip.open(folder/f'{name}.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.booster_.model_to_string(num_iteration=-1))
        curve = {key: {metric: list(map(float, seq)) for metric, seq in group.items()}
                 for key, group in model.evals_result_.items()}
        save(folder/f'{name}.json', dict(split=calls[-1], timing=timings[-1], curve=curve,
                                        rounds=model.booster_.current_iteration(), classes=model.classes_.tolist()))

    set_random_seed(seed)
    with patch.object(LGBMClassifier, 'fit', observe), patch.object(Pipeline, 'fit', timed):
        if candidate:
            output = fit_adaptive_lightgbm(inputs, n_jobs=8, seed=seed, on_fit=record,
                                            timeout=3240-(time.monotonic()-start))
            pipe = output.pipeline
            selected = output.selected.rate
        else:
            node = PipelineNode('lgbm')
            if k >= 100:
                node.parameters = dict(fit_time_limit=81.)
            pipe = Pipeline(node)
            pipe.fit(inputs, n_jobs=8, time_constraint=timedelta(seconds=324))
            record('native', pipe)
            selected = .1
    elapsed = time.monotonic()-start
    assert elapsed <= 3240 and all(0 < t <= cap <= 324 for cap, t in timings)
    save(folder/'training.json', dict(candidate=candidate, seed=seed, order=order,
                                     selected=selected, seconds=elapsed))
    return pipe, elapsed


def experiment(x, y, test, folder, candidate, seed):
    with threadpool_limits(limits=8):
        pipe, elapsed = train(x, y, folder, candidate, seed)
        start = time.monotonic()
        idx = np.arange(len(test))
        out = pipe.predict(dataset(test, idx), output_mode='full_probs')
        assert np.array_equal(out.idx, idx)
        p = valid(out.predict, len(test), len(np.unique(y)))
        np.savez(folder/'predictions.npz', primary=p, idx=idx)
        return p, elapsed, time.monotonic()-start


def run(dataset, config):
    from frameworks.shared.callee import result
    assert config.cores == 8 and config.max_runtime_seconds == 3600
    assert not os.environ.get('FEDOT_OPERATION_DEFAULTS_OVERLAY')
    folder = Path(config.framework_params['_capacity_dir'])
    side = str(config.framework_params['_h106']).lower()
    assert side in ('true', 'false') and 104916 <= int(config.seed) <= 104925
    p, elapsed, prediction = experiment(dataset.train.X, np.asarray(dataset.train.y).ravel().astype(int),
                                        dataset.test.X, folder, side == 'true', int(config.seed))
    truth = np.asarray(dataset.test.y).ravel().astype(int)
    np.save(folder/'truth.npy', truth)
    return result(output_file=config.output_predictions_file, predictions=p.argmax(1),
                  probabilities=p, truth=truth, target_is_encoded=True, models_count=1,
                  training_duration=elapsed, predict_duration=prediction)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
