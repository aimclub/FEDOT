"""H125. Start at the higher step, try the lower only if stopping was early."""
import json
from pathlib import Path
import sys

from pilot_rate_choice import choose, PINS
from summarize_rate_transfer import aggregate


def higher_first(pilots):
    order = sorted(pilots, key=lambda arm: -pilots[arm]['rate'])
    first = order[0]
    if len(order) == 1 or pilots[first]['retained'] == 100:
        return first, [first]
    action = 'adaptive' if pilots['adaptive']['validation'] < pilots['control']['validation'] else 'control'
    return action, order


def summarize(root):
    plain, control = {}, {}
    total = {'reference': 0, 'new': 0, 'new_trees': 0, 'reference_trees': 0}
    differences, extra = [], 0
    for host in PINS:
        def read(index):
            return json.loads((root/f'h{index}-{host}.json').read_text())
        panel = read(120)
        assert panel['manifest'] == PINS[host][1] and panel['host'] == host
        rows = {(task, f['fold']): row for f in read(90) for task, row in f['results'].items()}
        for entry in panel['rows']:
            key = entry['task'], entry['fold']
            r = rows.pop(key)
            assert r['status'] == 'valid' and r['splits'][''] == entry['split']
            pilots = entry['pilots']
            chosen, charged = higher_first(pilots)
            ref, second = choose(pilots, True)
            assert key not in plain
            extra += len(charged)-1
            if ref != chosen:
                differences.append(key)
            cells = r['cells']
            for name, p in pilots.items():
                assert (p['rate'], p['retained'], p['budget']) == (
                    cells[name]['rate'], cells[name+'_refit']['budget'], cells[name]['budget'])
            for name, arm, paid in [('reference', ref, list(pilots) if second else ['control']),
                                    ('new', chosen, charged)]:
                cost = sum(pilots[a]['budget'] for a in paid)+cells[arm+'_refit']['budget']
                total[name] += cost
                total[name+'_trees'] += cost*(1 if r['k'] == 2 else r['k'])
            loss = cells[chosen+'_refit']['loss']
            control[key] = loss/cells[ref+'_refit']['loss']
            plain[key] = loss/cells['control_refit']['loss']
        assert not rows
    assert len(control) == 342 and total['reference'] == 65139 and total['reference_trees'] == 384280
    full, fixed = aggregate(control), aggregate(plain)
    passed = (full['value'] <= 1.002 and fixed['value'] <= .99 and max(full['tasks'].values()) <= 1.02
              and total['new'] < total['reference'] and total['new_trees'] < total['reference_trees'])
    return dict(vs_h104=full, vs_plain=fixed, costs=total, extra=extra, changed=differences, passed=passed)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with (root/'h125-summary.json').open('x') as out:
        json.dump(summarize(root), out, indent=2, allow_nan=False)
