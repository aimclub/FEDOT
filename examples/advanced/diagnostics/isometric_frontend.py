"""H56. Collapse identical logistic input blocks without changing their Gram matrix."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from frontend_fit import evaluate, recheck, save, score

ROOT = Path(__file__).resolve().parent
ITEM = dict(key='(/n_scaling;)/n_logit', intervention='sqrt_two_single_block')


def compact(x):
    return np.sqrt(2.) * np.asarray(x, dtype=float)


def gram_error(x, y):
    x, y = x.astype(float), y.astype(float)
    expected = x @ x.T
    return float(np.max(np.abs(expected-y @ y.T))/max(1., np.max(np.abs(expected))))


def run(folder, source):
    from fedot.core.pipelines.node import PipelineNode
    original = PipelineNode._input_from_parents
    calls = []

    def transform(node, input_data, parent_operation, **kwargs):
        merged = original(node, input_data, parent_operation, **kwargs)
        assert merged.supplementary_data.previous_operations == ['scaling']
        assert node.operation.operation_type == 'logit'
        before = merged.features
        merged.features = compact(before)
        np.savez(folder/f'block-{len(calls)}.npz', ids=merged.idx, before=before, after=merged.features)
        calls.append(parent_operation)
        return merged

    with patch.object(PipelineNode, '_input_from_parents', transform):
        evaluate(folder, source, [ITEM])
    assert calls == ['fit', 'predict']*3


def audit():
    folder = ROOT/'single'
    source = ROOT/'train.csv'
    base = json.loads((ROOT/'h55-result.json').read_text())
    record = json.loads((folder/'0.json').read_text())
    assert record['fits'] == [[0, f, 8] for f in range(3)] and record['item'] == ITEM
    losses = recheck(folder, source, 0, ITEM['key'], record['fitness'])
    errors, widths, distances, flips = [], [], [], 0
    for i in range(6):
        with np.load(ROOT/'twin'/f'block-{i}.npz') as prev, np.load(folder/f'block-{i}.npz') as now:
            assert np.array_equal(prev['ids'], now['ids'])
            left, right = np.hsplit(prev['after'], 2)
            assert np.array_equal(left, right) and np.array_equal(left, now['before'])
            assert np.array_equal(now['after'], compact(left))
            widths.append(int(left.shape[1]))
            errors.append(gram_error(prev['after'], now['after']))
    for f in range(3):
        with np.load(ROOT/'twin'/f'0-{f}.npz') as prev, np.load(folder/f'0-{f}.npz') as now:
            for n in ('ids', 'target', 'classes'):
                assert np.array_equal(prev[n], now[n])
            a, b = prev['p'], now['p']
            assert abs(score(a, prev['target'].ravel())-base['folds'][f]) < 1e-10
            distances.append(float(.5*np.abs(a.astype(float)-b).sum(1).mean()))
            flips += int((a.argmax(1) != b.argmax(1)).sum())
    change = float(np.mean(losses)/base['duplicate']-1)
    return dict(loss=float(np.mean(losses)), folds=losses, change=change, widths=widths,
                errors=errors, tv=distances, flips=flips,
                passed=max(errors) < 1e-10 and abs(change) <= .01 and max(distances) < .01)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['run']:
        folder = ROOT/'single'
        folder.mkdir()
        run(folder, ROOT/'train.csv')
        save(ROOT/'result.json', audit())
    elif sys.argv[1:] == ['audit']:
        result = audit()
        assert result == json.loads((ROOT/'result.json').read_text())
        print(json.dumps(result))
    else:
        raise ValueError('run or audit')
