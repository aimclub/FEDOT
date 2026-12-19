"""H55: width-matched ablation of a mixed two-branch preprocessing forest."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

from frontend_fit import data, evaluate, recheck, save, score, tree

ROOT = Path(__file__).resolve().parent


def twin(x):
    assert x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % 2 == 0
    assert np.isfinite(x).all()
    half = x[:, x.shape[1]//2:]
    return np.hstack((half, half))


def candidate():
    report = json.loads((ROOT/'h54-result.json').read_text())
    item = min(report['fresh'], key=lambda r: r['loss'])
    root, parents = tree(item['key'])
    assert parents == (('normalization', ()), ('scaling', ()))
    assert root in ('rf', 'logit') and item['loss'] == report['transfer']
    return item


def run(folder, source, item):
    from fedot.core.pipelines.node import PipelineNode
    original = PipelineNode._input_from_parents
    root = tree(item['key'])[0]
    counter = []

    def replace(node, input_data, parent_operation, **kwargs):
        merged = original(node, input_data, parent_operation, **kwargs)
        assert node.operation.operation_type == root
        assert merged.supplementary_data.previous_operations == ['normalization', 'scaling']
        before = merged.features
        merged.features = twin(before)
        np.savez(folder/f'block-{len(counter)}.npz', before=before, after=merged.features, ids=merged.idx)
        counter.append(parent_operation)
        return merged

    with patch.object(PipelineNode, '_input_from_parents', replace):
        evaluate(folder, source, [dict(key=item['key'], intervention='scaled_twice')])
    assert counter == ['fit', 'predict']*3
    save(folder/'calls.json', counter)


def audit_blocks(folder, source):
    ids, x, y, labels = data(source)
    split = StratifiedKFold(3, shuffle=True, random_state=42).split(x, y)
    assert json.loads((folder/'calls.json').read_text()) == ['fit', 'predict']*3
    widths = []
    for f, (train, valid) in enumerate(split):
        for k, rows in enumerate((train, valid)):
            with np.load(folder/f'block-{2*f+k}.npz') as arrays:
                before, after = arrays['before'], arrays['after']
                assert np.array_equal(arrays['ids'].ravel(), ids[rows])
                assert before.shape == after.shape and not np.array_equal(before, after)
                left, right = np.hsplit(after, 2)
                assert np.array_equal(left, right) and np.array_equal(right, np.hsplit(before, 2)[1])
                assert np.isfinite(after).all()
                if k == 0:
                    widths.append(int(after.shape[1]))
                else:
                    assert after.shape[1] == widths[-1]
    return widths


def audit():
    folder = ROOT/'twin'
    source = ROOT/'train.csv'
    item = candidate()
    widths = audit_blocks(folder, source)
    record = json.loads((folder/'0.json').read_text())
    assert record['fits'] == [[0, f, 8] for f in range(3)]
    assert record['item'] == dict(key=item['key'], intervention='scaled_twice')
    losses = recheck(folder, source, 0, item['key'], record['fitness'])
    distances, flips = [], 0
    for f in range(3):
        with np.load(folder/f'0-{f}.npz') as new, np.load(ROOT/f'paired-{f}.npz') as ref:
            for field in ('ids', 'target', 'classes'):
                assert np.array_equal(new[field], ref[field])
            p, q = new['p'], ref['p']
            assert abs(score(q, new['target'].ravel().astype(int))-item['folds'][f]) < 1e-10
            distances.append(float(.5*np.abs(p.astype(float)-q).sum(1).mean()))
            flips += int((p.argmax(1) != q.argmax(1)).sum())
    assert abs(np.mean(item['folds'])-item['loss']) < 1e-10
    mean = float(np.mean(losses))
    return dict(model=item['root'], widths=widths, mixed=item['loss'], scaled=item['scaled'],
                duplicate=mean, folds=losses, change_vs_mixed=mean/item['loss']-1,
                within_one_percent=abs(mean/item['loss']-1) <= .01,
                materially_beats_scaled=mean <= .99*item['scaled'], tv=distances, flips=flips)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    if sys.argv[1:] == ['run']:
        folder = ROOT/'twin'
        folder.mkdir()
        run(folder, ROOT/'train.csv', candidate())
        save(ROOT/'result.json', audit())
    elif sys.argv[1:] == ['audit']:
        result = audit()
        assert result == json.loads((ROOT/'result.json').read_text())
        print(json.dumps(result))
    else:
        raise ValueError('run or audit')
