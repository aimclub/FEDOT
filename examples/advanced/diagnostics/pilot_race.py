"""H120. Compare pilot prefixes at matched cumulative learning rate on TRAIN."""
import json
import math
from pathlib import Path
import sys

from pilot_rate_choice import choose, PINS
from summarize_rate_transfer import aggregate


def checkpoint(rate):
    return {.075: 40, .15: 20, .2: 15}[rate]


def abandon(incumbent, baseline, challenger):
    """Use only the incumbent loss and the two prefixes up to rate x rounds = 3."""
    assert all(math.isfinite(x) and x >= 0 for x in [incumbent, *baseline, *challenger])
    if len(baseline) < 30 or not challenger:
        return False
    return challenger[-1] >= baseline[29] and min(challenger) >= incumbent


def extract(stage, host):
    """Read only the H90 pilot metadata and required curve prefixes."""
    import run_support_transfer as runner
    q = runner.queue
    assert q.sha(stage/'manifest.json') == PINS[host][1] and q.verify(stage) == 1551
    assert (stage/'QUEUE_FINISHED').exists()
    source = json.loads((stage/'protocol.json').read_text())
    rows = []
    for job in runner.jobs(source, host):
        root = stage/'jobs'/q.run_name(job)
        assert (root/'COMPLETE').exists() and json.loads((root/'STARTED').read_text())['job'] == job
        folder = root/'evidence'
        row = dict(task=job['task'], fold=job['fold'], pilots={}, prefixes={})
        for name in ['control', 'adaptive']:
            path = folder/f'{name}.json'
            if not path.exists():
                assert name == 'adaptive'
                continue
            rec = json.loads(path.read_text())
            values = json.loads((folder/f'{name}-curve.json').read_text())
            rate, it = rec['params']['learning_rate'], rec['rounds']
            assert rec['seed'] == 104732 and 1 <= it <= len(values) <= 100
            assert row.setdefault('split', rec['split']) == rec['split']
            row['pilots'][name] = dict(retained=it, rate=rate, budget=len(values), validation=values[it-1])
            row['prefixes'][name] = values[:30 if name == 'control' else checkpoint(rate)]
        rows.append(row)
    return dict(host=host, manifest=PINS[host][1], rows=rows)


def evaluate(row):
    # The paid branch is determined by the first pilot and proposed rate alone.
    pilots = row['pilots']
    baseline = pilots['control']
    alt = pilots.get('adaptive')
    if not alt or (alt['rate'] > .1) != (baseline['retained'] == 100):
        return 'control', 0, False
    prefix = row['prefixes']['adaptive']
    cost = checkpoint(alt['rate'])
    if len(prefix) == cost and abandon(baseline['validation'], row['prefixes']['control'], prefix):
        return 'control', cost, True
    return choose(pilots, True)[0], alt['budget'], False


def summarize(root):
    vs_plain, vs_full = {}, {}
    total = dict(full=0, race=0, full_extra=0, race_extra=0, full_trees=0, race_trees=0)
    stopped, lost = [], []
    for host in PINS:
        def read(index):
            return json.loads((root/f'h{index}-{host}.json').read_text())
        panel = read(120)
        assert panel['host'] == host and panel['manifest'] == PINS[host][1]
        previous = {(r['task'], r['fold']): r for r in read(103)['rows'] if r['panel'] == 90}
        assessment = {(t, f['fold']): c for f in read(90) for t, c in f['results'].items()}
        for r in panel['rows']:
            key = r['task'], r['fold']
            original = previous.pop(key)
            assert all(original[v] == r[v] for v in ('pilots', 'split'))
            assert key not in vs_full
            method, cost, cut = evaluate(r)
            full, paid = choose(r['pilots'], True)
            if cut:
                stopped.append(key)
            if full != method:
                assert cut
                lost.append(key)
            data = assessment.pop(key)
            cells = data['cells']
            assert data['status'] == 'valid' and data['splits'][''] == r['split']
            for name, meta in r['pilots'].items():
                assert cells[name]['rounds'] == meta['retained'] == cells[name+'_refit']['budget']
                assert len(r['prefixes'][name]) == min(meta['budget'], 30 if name == 'control'
                                                        else checkpoint(meta['rate']))
            actual = cells[method+'_refit']['loss']
            vs_plain[key] = actual/cells['control_refit']['loss']
            vs_full[key] = actual/cells[full+'_refit']['loss']
            for label, chosen, added in [('race', method, cost),
                                         ('full', full, r['pilots']['adaptive']['budget'] if paid else 0)]:
                charged = r['pilots']['control']['budget']+added+cells[chosen+'_refit']['budget']
                total[label] += charged
                total[label+'_extra'] += added
                total[label+'_trees'] += charged*(data['k'] if data['k'] > 2 else 1)
        assert not previous and not assessment
    assert len(vs_full) == 342 and total['full'] == 65139 and total['full_trees'] == 384280
    full, plain = aggregate(vs_full), aggregate(vs_plain)
    passed = (full['value'] <= 1.002 and max(full['tasks'].values()) <= 1.02 and plain['value'] <= .99
              and total['race_extra'] <= .9*total['full_extra'] and total['race'] < total['full'])
    return dict(vs_h104=full, vs_plain=plain, spent=total, abandoned=stopped, missed_choices=lost, passed=passed)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1] == 'extract':
        print(json.dumps(extract(Path(sys.argv[2]), sys.argv[3]), allow_nan=False))
    elif sys.argv[1] == 'summarize':
        print(json.dumps(summarize(Path(sys.argv[2])), indent=2, allow_nan=False))
