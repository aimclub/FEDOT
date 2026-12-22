"""H80–H81. Transfer fixed leaf interventions to H75 with separate assessment."""
import gzip
import json
import re
from unittest.mock import patch

import numpy as np

import nested_refit as nested

BASE_SETTINGS = nested.settings
BASE_INSPECT = nested.inspect_model
OPTIONS = {'smooth': {'path_smooth': 20.}, 'bounded': {'max_delta_step': 1.}}


def settings(n, k):
    base = BASE_SETTINGS(n, k)
    adaptive = base.get('adaptive', base['control'])
    return {arm: dict(adaptive, **params) for arm, params in OPTIONS.items()}


def inspect(text, params, k, actual, rows):
    canonical = BASE_INSPECT(text, params, k, actual, rows)
    for key in ('path_smooth', 'max_delta_step'):
        assert float(canonical.pop(key)) == params.get(key, 0)
    if 'max_delta_step' in params:
        leaves = re.findall(r'^leaf_value=(.*)$', text, re.M)[k:]
        peak = max((abs(float(x)) for seq in leaves for x in seq.split()), default=0.)
        assert peak <= params['learning_rate'] + 1e-9
    return canonical


def experiment(x, y, test, folder, fold):
    with patch.object(nested, 'settings', settings), patch.object(nested, 'inspect_model', inspect):
        return nested.experiment(x, y, test, folder, fold)


def audit(folder, reference, fold):
    with np.load(folder / 'partition.npz') as data, np.load(reference / 'partition.npz') as ref:
        assert all(np.array_equal(data[key], ref[key]) for key in ('train', 'assess', 'y'))
    with patch.object(nested, 'inspect_model', inspect):
        control = nested.audit(reference, fold)
        with patch.object(nested, 'settings', settings):
            candidate = nested.audit(folder, fold)
    assert all(candidate[key] == control[key] for key in ('splits', 'n', 'k', 'assess'))
    ref_name = 'adaptive' if 'adaptive' in control['cells'] else 'control'
    for suffix in ('', '_refit'):
        ref_key = ref_name + suffix
        expected = control['cells'][ref_key]
        candidate['cells']['baseline' + suffix] = expected
        invariant = None
        for src, name in [(reference, ref_key), (folder, 'bounded' + suffix), (folder, 'smooth' + suffix)]:
            rec = json.loads((src / f'{name}.json').read_text())
            assert rec['params']['learning_rate'] == expected['rate']
            with gzip.open(src / f'{name}.txt.gz', 'rt', encoding='utf8') as model:
                canonical = inspect(model.read(), rec['params'], candidate['k'],
                                    rec['rounds'], rec['split'][0][0])
            if invariant is None:
                invariant = canonical
            assert canonical == invariant
    return candidate


def run(dataset, config):
    fold = int(config.framework_params['_assessment_fold'])
    with patch.object(nested.base, 'experiment', lambda *args: experiment(*args, fold)):
        return nested.base.run(dataset, config)


if __name__ == '__main__':
    from frameworks.shared.callee import call_run
    call_run(run)
