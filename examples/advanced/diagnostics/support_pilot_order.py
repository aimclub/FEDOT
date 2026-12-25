"""H126. Use class support to set pilot order, retaining the option to compare."""
import json
from pathlib import Path
import sys

import higher_rate_first as prior


def order(pilots, counts):
    assert len(counts) >= 2 and min(counts) > 0
    if 85*min(counts) >= 100000:
        return prior.higher_first(pilots)
    original, second = prior.choose(pilots, True)
    return original, list(pilots) if second else ['control']


def summarize(root):
    # Extend the H125 accounting with the per-partition development counts.
    from summarize_rate_transfer import aggregate
    ratios, plain = {}, {}
    total = {'reference': 0, 'new': 0, 'new_trees': 0, 'reference_trees': 0}
    changes = []
    higher = extras = 0
    for host in prior.PINS:
        def read(index):
            return json.loads((root/f'h{index}-{host}.json').read_text())
        panel = read(120)
        assert panel['manifest'] == prior.PINS[host][1] and panel['host'] == host
        rows = {(task, f['fold']): row for f in read(90) for task, row in f['results'].items()}
        for entry in panel['rows']:
            key = entry['task'], entry['fold']
            r = rows.pop(key)
            assert r['status'] == 'valid' and r['splits'][''] == entry['split']
            assert sum(r['counts']) == r['n'] and len(r['counts']) == r['k']
            pilots = entry['pilots']
            chosen, charged = order(pilots, r['counts'])
            higher += charged[0] == 'adaptive'
            extras += len(charged)-1
            base, second = prior.choose(pilots, True)
            if chosen != base:
                changes.append(key)
            cells = r['cells']
            for name, arm, paid in [('reference', base, list(pilots) if second else ['control']),
                                    ('new', chosen, charged)]:
                cost = sum(pilots[a]['budget'] for a in paid)+cells[arm+'_refit']['budget']
                total[name] += cost
                total[name+'_trees'] += cost*(1 if r['k'] == 2 else r['k'])
            loss = cells[chosen+'_refit']['loss']
            ratios[key] = loss/cells[base+'_refit']['loss']
            plain[key] = loss/cells['control_refit']['loss']
        assert not rows
    assert len(ratios) == 342 and total['reference'] == 65139 and total['reference_trees'] == 384280
    full, fixed = aggregate(ratios), aggregate(plain)
    passed = (full['value'] <= 1.002 and fixed['value'] <= .99 and max(full['tasks'].values()) <= 1.02
              and total['new'] < total['reference'] and total['new_trees'] < total['reference_trees'])
    return dict(vs_h104=full, vs_plain=fixed, costs=total, extra=extras, higher=higher, changed=changes, passed=passed)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with (root/'h126-summary.json').open('x') as out:
        json.dump(summarize(root), out, indent=2, allow_nan=False)
