"""H86/H87. Interaction of two leaf safeguards with trial 48 on high-class tasks."""
import gzip
import json
from unittest.mock import patch

import numpy as np

import nested_stability as prior

nested = prior.nested


def settings(n, k):
    base = prior.BASE_SETTINGS(n, k)['control']
    joint = dict(base, max_delta_step=1., path_smooth=20.)
    rate = nested.transfer.rate(n, base['num_leaves'])
    arms = dict(joint=joint)
    if rate != joint['learning_rate']:
        arms['uncapped'] = dict(joint, learning_rate=rate)
    return arms


def experiment(x, y, test, folder, fold):
    with patch.object(nested, 'settings', settings), patch.object(nested, 'inspect_model', prior.inspect):
        return nested.experiment(x, y, test, folder, fold)


def audit(folder, old, baseline, fold):
    with np.load(folder / 'partition.npz') as data, np.load(old / 'partition.npz') as ref:
        assert all(np.array_equal(data[key], ref[key]) for key in ('train', 'assess', 'y'))
    previous = prior.audit(old, baseline, fold)
    with patch.object(nested, 'settings', settings), patch.object(nested, 'inspect_model', prior.inspect):
        candidate = nested.audit(folder, fold)
    assert all(previous[k] == candidate[k] for k in ('n', 'k', 'assess', 'splits'))
    for suffix in ('', '_refit'):
        invariant = None
        for arm in ['bounded', 'smooth', *settings(candidate['n'], candidate['k'])]:
            src = old if arm in ('bounded', 'smooth') else folder
            name = arm + suffix
            rec = json.loads((src / f'{name}.json').read_text())
            with gzip.open(src / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
                params = prior.inspect(model.read(), rec['params'], candidate['k'],
                                       rec['rounds'], rec['split'][0][0])
            if invariant is None:
                invariant = params
            assert invariant == params
    candidate['cells'].update(previous['cells'])
    return candidate


def run(dataset, config):
    fold = int(config.framework_params['_assessment_fold'])
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, fold)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
