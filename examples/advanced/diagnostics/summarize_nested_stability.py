"""Verify reused controls and equal-task transfer of the two interventions."""
import json
import math
from pathlib import Path

from summarize_rate_transfer import aggregate


def compare(tasks, arm, suffix, high):
    pairs = {}
    for task, splits in tasks.items():
        if (splits[0]['k'] >= 10) != high:
            continue
        numerator = sum(r['assess'] * r['cells'][arm + suffix]['loss'] for r in splits)
        denominator = sum(r['assess'] * r['cells']['baseline' + suffix]['loss'] for r in splits)
        pairs[task, 3] = numerator / denominator
    result = aggregate(pairs)
    if suffix and result is not None:
        result['passed'] = (len(pairs) == (5 if high else 11) and result['value'] <= .99
                            and result['wins'] > result['losses'] and max(result['tasks'].values()) <= 1.02)
    return result


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text())

    plan = read('h80-nested-stability-plan.json')
    tasks, failures = {}, []
    for host in plan['hosts']:
        ref = read(f'h78-{host}.json')
        controls = {(r['job']['task'], r['job']['part']): r for r in ref['results']}
        data = read(f'h80-{host}.json')
        assert data['host'] == host and data['verified'] == 1549
        for item in plan['tasks']:
            if item['host'] != host:
                continue
            name = item['name']
            rows = [r for r in data['results'] if r['job']['task'] == name]
            assert len(rows) == 3 and {r['job']['part'] for r in rows} == {0, 1, 2}
            if name not in data['complete']:
                failures.append(name)
                continue
            for r in rows:
                c = controls[name, r['job']['part']]
                assert r['status'] == c['status'] == 'valid' and r['k'] > 2
                assert all(r[k] == c[k] for k in ('n', 'k', 'assess', 'splits'))
                key = 'adaptive' if 'adaptive' in c['cells'] else 'control'
                for suffix in ('', '_refit'):
                    assert r['cells']['baseline' + suffix] == c['cells'][key + suffix]
                for arm in ('bounded', 'smooth'):
                    early, full = r['cells'][arm], r['cells'][arm + '_refit']
                    assert 0 < full['rounds'] <= full['budget'] == early['rounds'] <= early['budget'] <= 100
                    assert early['rate'] == full['rate'] == c['cells'][key]['rate']
                    assert all(math.isfinite(a['loss']) and a['loss'] > 0 for a in (early, full))
            tasks[name] = rows
    assert len(tasks) + len(failures) == 16
    out = dict(incomplete=failures)
    for tag, arm in (('h80', 'bounded'), ('h81', 'smooth')):
        out[tag] = {label: dict(refit=compare(tasks, arm, '_refit', high),
                                stopped=compare(tasks, arm, '', high))
                    for label, high in [('primary', True), ('transfer', False)]}
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
