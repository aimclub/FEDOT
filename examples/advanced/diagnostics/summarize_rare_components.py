"""Paired TRAIN effects at fixed, paid H101 horizons."""
import json
import math
from pathlib import Path

from summarize_plain_horizon import summarize as check_plain
from summarize_rate_transfer import aggregate


def passes(loss, minority):
    return bool(loss and loss['pairs'] == 18 and loss['wins'] == 2 and loss['value'] <= .99
                and max(minority['tasks'].values()) <= 1.02)


def summarize(root):
    assert check_plain(root)['valid'] == 18

    def load(n, size):
        report = json.loads((root / f'h{n}-ruthenium.json').read_text())
        assert report['verified'] == size and report['host'] == 'ruthenium'
        pairs = {(r['job']['task'], r['job']['fold']): r for r in report['results']}
        assert len(pairs) == len(report['results']) == 18
        return pairs

    early, late, new = load(101, 1566), load(109, 1574), load(110, 1583)
    assert early.keys() == late.keys() == new.keys()
    pairs = {k: v for k, v in new.items() if v['status'] == 'valid'}
    for key, r in pairs.items():
        assert r['plain'] == late[key]['cells']['plain_long']
        for c in r['cells'].values():
            assert 0 < c['rounds'] <= c['budget'] == r['plain']['budget']
            assert math.isfinite(c['loss']) and 0 < c['loss']
            d = c['detail']
            assert d['rare_count'] == early[key]['detail']['control_refit']['rare_count']
            w = d['rare_count'] / early[key]['assess']
            assert abs(w * d['rare_loss'] + (1 - w) * d['common_loss'] - c['loss']) < 1e-12

    def component(arm):
        def compare(baseline):
            return aggregate({k: r['cells'][arm]['loss'] / (r['plain'] if baseline == 'long'
                              else early[k]['cells'][baseline])['loss'] for k, r in pairs.items()})

        def metric(name, diff=False):
            values = {}
            for k, r in pairs.items():
                a = r['cells'][arm]['detail'][name]
                b = early[k]['detail']['control_refit'][name]
                values[k] = a - b if diff else a / b
            return aggregate(values, difference=diff)

        loss, minority = compare('long'), metric('rare_loss')
        return dict(vs_long=loss, vs_joint=compare('joint_refit'), vs_original=compare('control_refit'),
                    minority=minority, majority=metric('common_loss'), auc=metric('auc', True), ap=metric('ap', True),
                    retained=sum(r['cells'][arm]['rounds'] for r in pairs.values()), passed=passes(loss, minority))

    interaction = aggregate({k: early[k]['cells']['joint_refit']['loss'] * r['plain']['loss']
                             / (r['cells']['bound']['loss'] * r['cells']['smooth']['loss'])
                             for k, r in pairs.items()})
    return dict(valid=len(pairs), missing=sorted(new.keys() - pairs.keys()), interaction=interaction,
                bound=component('bound'), smooth=component('smooth'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
