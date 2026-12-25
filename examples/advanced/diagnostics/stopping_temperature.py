"""H150. Transfer pilot stopping-set temperature to an existing full development booster."""
import gzip
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from cross_temperature import sha, read, save, scale, beta_for, loss


def frame(root, ids, fold, size):
    import pyarrow.parquet as pq
    import pyarrow as pa
    task, dataset = ids
    splits = root/'tasks'/str(task)/'datasplits.arff'
    with splits.open() as stream:
        index = [int(row.split(',')[1]) for row in stream
                 if row.startswith('TRAIN,') and row.strip().endswith(f',0,{fold}')]
    assert len(set(index)) == len(index) == size and min(index) >= 0
    data = root/'datasets'/str(dataset)/f'dataset_{dataset}.pq'
    columns = pq.read_schema(data).names
    assert columns.count('class') == 1
    columns.remove('class')
    pa.set_cpu_count(8)
    pa.set_io_thread_count(1)
    values = pq.read_table(data, columns=columns, use_threads=False)
    assert 'class' not in values.column_names
    return values.take(index).to_pandas(use_threads=False, ignore_metadata=True)


def collect(old, x, y, train):
    from fedot.core.data.data_split import train_test_data_setup
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        convert_to_dataframe,
    )
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import Booster, LGBMClassifier
    from leaf_schedule import fingerprint
    from stack_capacity import dataset

    set_random_seed(104732)
    with (patch.object(Pipeline, 'fit', side_effect=AssertionError('no retraining')),
          patch.object(LGBMClassifier, 'fit', side_effect=AssertionError('no new trees'))):
        pipe = Pipeline(PipelineNode('lgbm'))
        data = pipe._preprocess(dataset(x, train, y)).get_not_encoded_data()
        a, b = train_test_data_setup(data)
        features, labels = convert_to_dataframe(b, True)
        parts = [fingerprint(*convert_to_dataframe(a, True)), fingerprint(features, labels)]
        pilot = read(old/'joint_initial.json')
        assert parts == pilot['split']
        assert fingerprint(*convert_to_dataframe(data, True)) == read(old/'joint_refit.json')['split'][0]
        assert read(old/'joint-choice.json') == [.1, pilot['rounds']]
        with gzip.open(old/'joint_initial.txt.gz', 'rt', encoding='utf8') as stream:
            model = Booster(model_str=stream.read())
        assert model.current_iteration() == pilot['rounds'] and int(model.params['num_threads']) == 8
        p = model.predict(features, num_threads=8)
        return p, np.asarray(labels).ravel().astype(int), parts


def endpoint(old, p, labels):
    expected = read(old/'joint_initial-endpoint.json')['loss']
    assert abs(loss(p, labels)-expected) <= 1e-8
    return expected


def independent(p, labels, beta, raw, adjusted):
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp
    z = np.log(np.maximum(p, 1e-300))

    def objective(b):
        return float(np.mean(logsumexp(b*z, axis=1)-b*z[np.arange(len(labels)), labels]))

    sol = minimize_scalar(objective, bounds=(.5, 2.), method='bounded', options={'xatol': 1e-9})
    assert .5 <= beta <= 2 and sol.success
    assert objective(beta) <= min(sol.fun, objective(1.))+1e-10
    other = np.maximum(raw, 1e-300)**beta
    assert np.allclose(other/other.sum(1, keepdims=True), adjusted, rtol=0, atol=1e-13)


def case(folder, old, r, plan, audit):
    j = r['job']
    path = folder/(old.parent.name+'.npz')
    start = time.monotonic()
    with np.load(old/'partition.npz') as data:
        y, train, assess = data['y'], data['train'], data['assess']
    from near_full_leaves import split
    assert all(np.array_equal(a, b) for a, b in zip(split(y), (train, assess)))
    assert len(train) == r['n'] and len(assess) == r['assess']
    assert r['results']['joint']['extra'] is None
    if not audit:
        x = frame(folder.parents[2]/'input/org/openml/www', plan['datasets'][j['task']], j['fold'], len(y))
        assert x.shape == (len(y), r['width'])
        p, labels, parts = collect(old, x, y, train)
        endpoint(old, p, labels)
        beta = beta_for(np.log(np.maximum(p, 1e-300)), labels)
    else:
        with np.load(path) as data:
            p, labels, beta = data['p'], data['labels'], float(data['beta'])
            adjusted = data['adjusted']
            assert np.array_equal(data['idx'], assess)
            parts = [[int(n), digest] for n, digest in data['parts']]
    assert parts == read(old/'joint_initial.json')['split']
    assert p.shape == (parts[1][0], r['k'])
    stopping = endpoint(old, p, labels)
    with np.load(old/'joint_refit.npz') as data:
        raw = data['p']
        assert np.array_equal(data['idx'], assess) and raw.shape == (len(assess), r['k'])
    if audit:
        independent(p, labels, beta, raw, adjusted)
    else:
        adjusted = scale(np.log(np.maximum(raw, 1e-300)), beta)
        with path.open('xb') as f:
            np.savez(f, idx=assess, p=p, labels=labels, beta=beta, adjusted=adjusted, parts=parts)
    assert np.array_equal(adjusted.argmax(1), raw.argmax(1))
    original = loss(raw, y[assess])
    assert abs(original-r['results']['joint']['loss']) < 1e-11
    seconds = time.monotonic()-start
    assert seconds <= plan['max_case_seconds']
    assert seconds + read(old/'duration.json')['seconds'] <= 3240
    return dict(job=j, beta=beta, stopping=stopping, raw=original, scaled=loss(adjusted, y[assess]),
                pilot_sha=sha(old/'joint_initial.txt.gz'), input_sha=sha(old/'joint_refit.npz'),
                saved=sha(path)), seconds


def main(action, host, pin):
    assert __debug__ and action in ('run', 'audit')
    folder = Path(__file__).resolve().parent
    t = time.monotonic()
    assert sha(folder/'manifest.json') == pin
    for name, digest in read(folder/'manifest.json').items():
        assert sha(folder/name) == digest
    plan = read(folder/'protocol.json')
    old = folder.with_name(plan['source'])
    report = folder.parent/plan['audit']
    assert [sha(old/'manifest.json'), sha(report)] == plan['digests'][host]
    assert (old/'QUEUE_FINISHED').exists()
    for path, digest in read(old/'manifest.json')['files'].items():
        assert sha(old/path) == digest
    data = read(report)
    assert data['host'] == host and data['manifest'] == plan['digests'][host][0]
    audit = action == 'audit'
    if not audit:
        utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        assert utc < plan['cutoff']
        save(folder/'STARTED', dict(host=host, utc=utc, manifest=pin))
    records, timings = [], []
    for r in data['records']:
        assert audit or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) < plan['cutoff']
        j = r['job']
        assert r['status'] == 'valid' and j['seed'] == 104732 and j['side'] == 'nearfull'
        assert j['task'] in plan['datasets'] and j['fold'] in plan['folds']
        name = f"{j['suite']}.{j['task']}.fold{j['fold']}.nearfull"
        run = old/'jobs'/name
        assert (run/'COMPLETE').exists() and read(run/'STARTED')['job'] == j
        row, seconds = case(folder, run/'evidence', r, plan, audit)
        records.append(row)
        timings.append(seconds)
        print(name, seconds, flush=True)
    total = time.monotonic()-t
    assert total <= plan['max_host_seconds']
    if audit:
        result = read(folder/'COMPLETE')
        assert result['records'] == records and result['seconds'] <= plan['max_host_seconds']
        assert max(result['timings']) <= plan['max_case_seconds'] and sum(result['timings']) <= result['seconds']
        assert read(folder/'STARTED')['manifest'] == pin
        save(folder/'independent.json', dict(host=host, manifest=pin, records=records,
                                             seconds=result['seconds'], audit_seconds=total, timings=result['timings']))
    else:
        save(folder/'COMPLETE', dict(records=records, seconds=total, timings=timings))
    print(action, len(records), total)


if __name__ == '__main__':
    main(*sys.argv[1:])
