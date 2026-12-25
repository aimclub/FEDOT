"""H147. Refresh only the leaf values of the retained joint pilot using all development rows."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import leaf_schedule as base
from stack_capacity import dataset, save, valid


def read(folder, name):
    return json.loads((folder/(name+'.json')).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(folder):
    stage = next(p for p in folder.resolve().parents if p.name == 'refresh-leaves-20261225')
    old = stage.with_name('near-full-leaves-20261225')
    if folder.parent.name == 'preflight':
        return old/'preflight/smoke1'
    job = folder.parent.name
    assert job.endswith('.refresh') and folder.parent.parent == stage/'jobs'
    return old/'jobs'/(job[:-len('.refresh')]+'.nearfull')/'evidence'


def compare_trees(before, after, k, rounds):
    def split_data(text):
        return re.findall(r'^(?:Tree|num_leaves|split_feature|threshold|decision_type|left_child|right_child|'
                          r'cat_boundaries|cat_threshold)=.*$', text, re.M)

    assert len(re.findall(r'^Tree=', after, re.M)) == k*rounds
    assert split_data(before) == split_data(after)
    a, b = [re.findall(r'^leaf_value=(.*)$', s, re.M) for s in (before, after)]
    assert len(a) == len(b) == k*rounds
    return sum(x != y for x, y in zip(a, b))


def pilot(old):
    rate, it = read(old, 'joint-choice')
    key = 'joint_initial' if rate == .1 else 'joint_extra'
    assert read(old, key)['rounds'] == it
    return key, it


def experiment(x, y, test, folder, old):
    from func_timeout import func_timeout
    from fedot.core.data.data_split import train_test_data_setup
    from fedot.core.operations.evaluation.operation_implementations.models.boostings_implementations import (
        convert_to_dataframe,
    )
    from fedot.core.pipelines.node import PipelineNode
    from fedot.core.pipelines.pipeline import Pipeline
    from fedot.core.utils import set_random_seed
    from lightgbm import Booster, LGBMClassifier

    start = time.monotonic()
    key, it = pilot(old)
    with np.load(old/'partition.npz') as data:
        assert np.array_equal(data['y'], y)
        train, assess = data['train'], data['assess']
    assert np.array_equal(np.sort(np.r_[train, assess]), np.arange(len(y)))
    k = len(np.unique(y))
    set_random_seed(104732)

    def update():
        pipe = Pipeline(PipelineNode('lgbm'))
        data = pipe._preprocess(dataset(x, train, y)).get_not_encoded_data()
        a, b = train_test_data_setup(data)
        parts = [base.fingerprint(*convert_to_dataframe(frame, True)) for frame in [a, b]]
        full, labels = convert_to_dataframe(data, True)
        fingerprint = base.fingerprint(full, labels)
        assert parts == read(old, key)['split'] and [fingerprint, [0, None]] == read(old, 'joint_refit')['split']
        with gzip.open(old/(key+'.txt.gz'), 'rt', encoding='utf8') as f:
            text = f.read()
        model = Booster(model_str=text)
        assert model.current_iteration() == it and int(model.params['num_threads']) == 8
        assert model.params['objective'] == 'multiclass' and int(model.params['num_class']) == k
        # Archived host preflight called model.refit(full, labels, decay_rate=.9, num_threads=8).
        raise RuntimeError('H147 disabled after native failure during synthetic preflight')

    with (threadpool_limits(limits=8), patch.object(Pipeline, 'fit', side_effect=AssertionError('no retraining')),
          patch.object(LGBMClassifier, 'fit', side_effect=AssertionError('no new trees'))):
        t = time.monotonic()
        model, pipe, original, parts, full = func_timeout(324, update)
        elapsed = time.monotonic()-t
        assert elapsed <= 324
        with gzip.open(folder/'refresh.txt.gz', 'xt', encoding='utf8', compresslevel=1) as stream:
            stream.write(model.model_to_string(num_iteration=-1))
        for tag, frame, idx in [('assessment', x, assess), ('predictions', test, np.arange(len(test)))]:
            data = pipe._preprocess(dataset(frame, idx), is_fit_stage=False).get_not_encoded_data()
            features, _ = convert_to_dataframe(data, True)
            assert np.array_equal(data.idx, idx)
            if tag == 'assessment':
                reference = valid(original.predict(features, num_threads=8), len(idx), k)
                with np.load(old/(key+'.npz')) as saved:
                    assert np.array_equal(saved['idx'], idx) and np.allclose(reference, saved['p'], atol=1e-10, rtol=0)
            p = valid(model.predict(features, num_threads=8), len(idx), k)
            np.savez(folder/(tag+'.npz'), primary=p, idx=idx)
    total = time.monotonic()-start
    assert total <= 3240
    save(folder/'refresh.json', dict(model=sha(old/(key+'.txt.gz')), partition=sha(old/'partition.npz'),
                                     split=parts, full=full, elapsed=elapsed, duration=total, rounds=it))
    return p, total


def audit(folder, old):
    d = read(folder, 'refresh')
    key, it = pilot(old)
    assert d['model'] == sha(old/(key+'.txt.gz')) and d['partition'] == sha(old/'partition.npz')
    assert d['rounds'] == it and d['split'] == read(old, key)['split']
    assert [d['full'], [0, None]] == read(old, 'joint_refit')['split']
    with np.load(old/'partition.npz') as data:
        idx = data['assess']
        y = data['y'][idx]
        k = len(np.unique(data['y']))
        assert d['full'][0] == len(data['train'])
    with gzip.open(old/(key+'.txt.gz'), 'rt', encoding='utf8') as f:
        before = f.read()
    with gzip.open(folder/'refresh.txt.gz', 'rt', encoding='utf8') as f:
        after = f.read()
    changes = compare_trees(before, after, k, it)
    actual = dict(re.findall(r'^\[(\w+): (.*?)\]$', after, re.M))
    assert int(actual['num_threads']) == 8 and float(actual['refit_decay_rate']) == .9
    scores = {}
    for arm, path, field in [('pilot', old/(key+'.npz'), 'p'), ('rebuilt', old/'joint_refit.npz', 'p'),
                             ('refresh', folder/'assessment.npz', 'primary')]:
        with np.load(path) as data:
            assert np.array_equal(idx, data['idx'])
            p = valid(data[field], len(y), k)
            scores[arm] = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())
    prior = read(old, 'duration')
    start = 0 if prior['order'][0] == 'joint' else 2+int((old/'plain_extra.json').exists())
    end = start+1+int((old/'joint_extra.json').exists())
    paid, replaced = sum(prior['times'][start:end]), prior['times'][end]
    assert 0 < d['elapsed'] <= 324 and paid + d['duration'] <= 3240
    return dict(loss=scores, pilot_fit=paid, replaced_fit=replaced, refresh_fit=d['elapsed'],
                k=k, rounds=it, changes=changes, model=d['model'], partition=d['partition'])


def run(dataset, config):
    with patch.object(base, 'experiment', lambda *args: experiment(*args, old=source(args[-1]))):
        return base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
