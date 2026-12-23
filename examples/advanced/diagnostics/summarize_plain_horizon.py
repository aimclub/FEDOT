"""H109. Complete both rate-0.1 horizon comparisons on the same TRAIN partitions."""
import json
from pathlib import Path

from summarize_rate_transfer import aggregate
from summarize_rare_horizon import passed, summarize as check_rare


def check(row, ref):
    cell = row['cells']['plain_long']
    assert cell['split'] == ref['splits']['_refit']
    assert 0 < cell['rounds'] <= cell['budget'] == ref['cells']['joint_refit']['budget']
    assert cell['budget'] > ref['cells']['control_refit']['budget']
    metrics = row['detail']
    assert metrics['rare_count'] == ref['detail']['joint_refit']['rare_count']
    share = metrics['rare_count'] / ref['assess']
    assert 0 < share < 1 and 0 <= metrics['auc'] <= 1 and 0 <= metrics['ap'] <= 1
    assert abs(cell['loss'] - share * metrics['rare_loss'] - (1 - share) * metrics['common_loss']) < 1e-12


def summarize(root):
    assert check_rare(root)['valid'] == 18

    def load(n):
        data = json.loads((root / f'h{n}-ruthenium.json').read_text())
        assert data['verified'] == (1574 if n == 109 else 1566)
        rows = {(r['job']['task'], r['job']['fold']): r for r in data['results']}
        assert len(rows) == len(data['results']) == 18
        return rows

    earlier, current = load(101), load(109)
    assert earlier.keys() == current.keys()
    metrics = {k: {} for k in ('long_vs_plain', 'joint_vs_long', 'interaction',
                               'ap_delta', 'auc_delta', 'rare_loss', 'common_loss')}
    retained = requested = 0
    failed = []
    for key, row in current.items():
        ref = earlier[key]
        if row['status'] != 'valid':
            failed.append(key)
            continue
        check(row, ref)
        c = ref['cells']
        cell = row['cells']['plain_long']
        retained += cell['rounds']
        requested += cell['budget']
        plain = c['control_refit']['loss']
        ratio = c['joint_refit']['loss'] / cell['loss']
        metrics['long_vs_plain'][key] = cell['loss'] / plain
        metrics['joint_vs_long'][key] = ratio
        metrics['interaction'][key] = ratio / (c['matched']['loss'] / plain)
        for k in ('ap', 'auc', 'rare_loss', 'common_loss'):
            a, b = row['detail'][k], ref['detail']['control_refit'][k]
            if k in ('ap', 'auc'):
                metrics[k + '_delta'][key] = a - b
            else:
                metrics[k][key] = a / b
    summary = {k: aggregate(v, difference=k.endswith('_delta')) for k, v in metrics.items()}
    return dict(valid=18-len(failed), failed=failed, retained=retained, requested=requested,
                passed=passed(summary['long_vs_plain']), **summary)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
