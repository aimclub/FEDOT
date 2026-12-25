"""Assess the fixed stopping-set coefficient on the pilot that supplied it."""
from pathlib import Path
import sys
import time

import numpy as np

from cross_temperature import loss, read, save, scale, sha


def tally(raw, adjusted, y):
    assert np.array_equal(raw.argmax(1), adjusted.argmax(1))
    first, second = loss(raw, y), loss(adjusted, y)
    idx = np.arange(len(y))
    delta = np.log(np.maximum(raw[idx, y], 1e-15))-np.log(np.maximum(adjusted[idx, y], 1e-15))
    wrong = raw.argmax(1) != y
    assert abs(delta.mean()-(second-first)) < 1e-11
    return dict(raw=first, scaled=second, n=len(y), errors=int(wrong.sum()),
                wrong_delta=float(delta[wrong].sum()/len(y)), right_delta=float(delta[~wrong].sum()/len(y)))


def compute(old, saved, rec, ref, independent):
    from scipy.special import softmax
    assert rec['job'] == ref['job'] and sha(saved) == rec['saved']
    assert sha(old/'joint_initial.txt.gz') == rec['pilot_sha']
    assert sha(old/'joint_refit.npz') == rec['input_sha']
    with np.load(old/'partition.npz') as data:
        idx = data['assess']
        y = data['y'][idx]
        assert len(y) == ref['assess'] and np.intersect1d(idx, data['train']).size == 0
    with np.load(saved) as d:
        assert np.array_equal(d['idx'], idx) and float(d['beta']) == rec['beta']
    beta = rec['beta']
    assert .5 <= beta <= 2 and ref['results']['joint']['extra'] is None
    d = read(old/'duration.json')
    assert len(d['times']) == 4 and sorted(d['order']) == ['joint', 'plain']
    pilot, refit = d['times'][0:2] if d['order'][0] == 'joint' else d['times'][2:4]
    assert 0 < pilot <= 324 and 0 < refit <= 324
    assert pilot+refit == ref['results']['joint']['fit']
    scores = {}
    for key in ('initial', 'refit'):
        path = old/f'joint_{key}.npz'
        with np.load(path) as data:
            assert np.array_equal(data['idx'], idx)
            raw = data['p'].astype(float)
        assert raw.shape == (len(y), ref['k'])
        if independent:
            adjusted = softmax(beta*np.log(np.clip(raw, 1e-300, 1)), axis=1)
        else:
            adjusted = scale(np.log(np.maximum(raw, 1e-300)), beta)
        scores[key] = tally(raw, adjusted, y)
    for k in ['raw', 'scaled']:
        assert abs(scores['refit'][k]-rec[k]) < 1e-11
    return dict(job=rec['job'], beta=beta, assessments=scores, pilot_fit=pilot, refit_fit=refit,
                initial_sha=sha(old/'joint_initial.npz'))


def verify(one, other):
    assert len(one) == len(other)
    for x, y in zip(one, other):
        assert x.keys() == y.keys()
        for k in x:
            if k != 'assessments':
                assert x[k] == y[k]
                continue
            for arm in ['initial', 'refit']:
                for metric, value in x[k][arm].items():
                    assert abs(y[k][arm][metric]-value) < 1e-11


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
    previous = folder.with_name(plan['previous'])
    link = read(folder/'parent.json')
    assert sha(previous/'independent.json') == link['audit']
    assert sha(previous/'manifest.json') == link['manifest']
    data = read(previous/'independent.json')
    assert data['manifest'] == link['manifest'] and data['host'] == host
    for stage in (old, previous):
        entries = read(stage/'manifest.json')
        for path, digest in entries.get('files', entries).items():
            assert sha(stage/path) == digest
    audit = action == 'audit'
    if not audit:
        utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        assert utc < plan['cutoff']
        save(folder/'STARTED', dict(host=host, utc=utc, manifest=pin))
    records = []
    refs = read(report)['records']
    assert len(refs) == len(data['records'])
    for r, ref in zip(data['records'], refs):
        j = r['job']
        name = f"{j['suite']}.{j['task']}.fold{j['fold']}.nearfull"
        records.append(compute(old/'jobs'/name/'evidence', previous/(name+'.npz'), r, ref, audit))
    total = time.monotonic()-t
    assert total < plan['max_host_seconds']
    if audit:
        result = read(folder/'COMPLETE')
        verify(result['records'], records)
        assert result['seconds'] <= plan['max_host_seconds']
        save(folder/'independent.json', dict(host=host, manifest=pin, records=records, parent=link,
                                             seconds=result['seconds'], audit_seconds=total))
    else:
        save(folder/'COMPLETE', dict(records=records, seconds=total))
    print(action, len(records), total)


if __name__ == '__main__':
    main(*sys.argv[1:])
