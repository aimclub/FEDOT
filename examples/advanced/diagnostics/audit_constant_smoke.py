"""Audit only the retained 85-row H139 smoke with constant class trees."""
import gzip
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

import root_output


def audit(folder):
    assert folder.name == 'smoke1' and folder.parent.name == 'preflight'
    record = json.loads((folder/'pilot.json').read_text())
    assert record['split'][0][0] == 68 and record['split'][1][0] == 17
    with gzip.open(folder/'pilot.txt.gz', 'rt', encoding='utf8') as f:
        text = f.read()
    assert re.findall(r'^Tree=(\d+)$', text, re.M) == ['0', '1', '2']
    assert re.findall(r'^num_leaves=(\d+)$', text, re.M) == ['1']*3
    assert not re.findall(r'^internal_count=(\d+)', text, re.M)
    params = dict(re.findall(r'^\[(\w+): (.*?)\]$', text, re.M))
    assert params['data_sample_strategy'] == 'bagging'
    for k, v in dict(num_threads=8, min_data_in_leaf=20, early_stopping_round=30, num_iterations=20,
                     bagging_fraction=.3, bagging_freq=1, num_leaves=34, learning_rate=.1).items():
        assert float(params[k]) == v
    with np.load(folder/'assessment.npz') as data:
        assert data['primary'].shape == (5, 3) and np.allclose(data['primary'], data['primary'][0])
    with patch.multiple(root_output.prior, tree_check=lambda *_: None, params=root_output.params,
                        partition=root_output.partition):
        result = root_output.prior.audit(folder, 'omit')
    assert result['n'] == 85 and result['rounds'] == 1 and result['k'] == 3
    output = json.loads((folder/'output.json').read_text())
    assert output == dict(native_rows=[], requested=[85], returned_none=True, prediction_seconds=0.)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(audit(Path('preflight/smoke1')))
