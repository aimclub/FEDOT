"""H154. Measure two terminal predictions independently of model training."""
from contextlib import contextmanager
import gzip
import hashlib
import json
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold

from multiclass_patience import base, config, model_check
from root_output import observe_fit


FOLDS = [0, 1, 2, 4, 7, 9]


def split(y):
    idx = np.arange(len(y))
    pool = next(StratifiedKFold(5, shuffle=True, random_state=104890).split(idx, y))[1]
    sub = list(StratifiedKFold(4, shuffle=True, random_state=104938).split(pool, y[pool]))
    assess = np.sort(pool[sub[1][1]])
    others = pool[np.concatenate([sub[k][1] for k in (0, 2, 3)])]
    assert not np.intersect1d(assess, others).size
    train = np.setdiff1d(idx, assess)
    assert np.array_equal(np.unique(y[train]), np.unique(y))
    return train, assess


def order(fold):
    return ['plain', 'omit'][::1 if FOLDS.index(fold) % 2 == 0 else -1]


@contextmanager
def settings():
    def params(n, k, arm):
        assert arm in ('plain', 'omit')
        return config(n, k, 'short')

    with patch.multiple(base, split=split, order=order, config=params, model_check=model_check):
        yield


def experiment(x, y, test, folder, fold):
    from lightgbm import LGBMClassifier
    fit = base.nested.fit

    def observed(x, y, train, assess, name, *args, **kwargs):
        # Chain the per-pilot endpoint recorder installed by base.experiment.
        native = LGBMClassifier.fit
        trace = dict(native_rows=[], requested=[], prediction_seconds=0., before=[])
        arm = name.split('_')[0]

        def capture(model, *a, **kw):
            value = native(model, *a, **kw)
            data = model.booster_.model_to_string(num_iteration=-1).encode()
            trace['before'].append(hashlib.sha256(data).hexdigest())
            return value

        with observe_fit(arm, trace), patch.object(LGBMClassifier, 'fit', capture):
            result = fit(x, y, train, assess, name, *args, **kwargs)
        base.save(folder/(name+'-trace.json'), trace)
        return result

    with settings(), patch.object(base.nested, 'fit', observed):
        return base.experiment(x, y, test, folder, fold)


def audit(folder, fold):
    with settings():
        result = base.audit(folder, fold)
    assert result['fits'] == 4 and list(result['results']) == order(fold)
    actual = {}
    savings = {}
    regular = True
    for arm in order(fold):
        r = result['results'][arm]
        curve = json.loads((folder/f'{arm}_initial-curve.json').read_text())
        regular &= (len(curve) == min(100, r['horizon']+10)
                    and np.argmin(curve)+1 == r['horizon'] == r['actual'])
        for suffix in ('initial', 'refit'):
            key = arm+'_'+suffix
            trace = json.loads((folder/(key+'-trace.json')).read_text())
            assert trace['requested'] == [result['n']] and trace['returned_none'] == (arm == 'omit')
            assert trace['native_rows'] == ([] if arm == 'omit' else [result['n']])
            seconds = trace['prediction_seconds']
            assert 0 <= seconds < r['fit'] and (seconds == 0.) == (arm == 'omit')
            if arm == 'plain':
                savings[suffix] = seconds
            with gzip.open(folder/(key+'.txt.gz'), 'rb') as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            with np.load(folder/(key+'.npz')) as data:
                probs = hashlib.sha256(data['p'].tobytes()).hexdigest()
            before, = trace['before']
            actual[key] = dict(before=before, after=digest, probs=probs)
    equal = {}
    for suffix in ('initial', 'refit'):
        a, b = [actual[arm+'_'+suffix] for arm in order(fold)]
        equal[suffix] = a == b and a['before'] == a['after']
    return dict(result, equal=equal, regular=bool(regular), hashes=actual, normal_output_seconds=savings)


def run(dataset, config):
    fold = int(config.framework_params.get('_order_fold', 0))
    with patch.object(base.nested.base, 'experiment', lambda *args: experiment(*args, fold=fold)):
        return base.nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
