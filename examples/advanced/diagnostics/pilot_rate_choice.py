"""H103/H104. Choose a rate using the paid stopping split, assess on other TRAIN rows."""
from collections import defaultdict
import json
import math
from pathlib import Path


PINS = {
    "ruthenium": [
        "220b6d68ef76bd950d3996deccb08765fe1e289a6c4f406cc0ea814e40f5e3e5",
        "75292e4aee83f0b18c478961940c5f9d04c76a7595d9b293f81ddb037426812a"
    ],
    "copper": [
        "5ffa6df8c69ffc114dd059f748bcdc307c5077a4897c09f084059a11f2606938",
        "7500d35e738f56d9c1dbf69501867e0f4a3faf3000362e1d21bc1b0f22bcf14a"
    ],
    "dysprosium": [
        "a7d091b57dd60806afde025f7ec03d30a731b35636ac658f1264ea278ee9d4b1",
        "5c9efa867c7e90c46432961a74fd44d842ffb46f2166b98f2638db8f4ae0a225"
    ]
}


def extract(stage, host):
    """Run read-only on a host. No access to assessment predictions or outer data."""
    import numpy as np
    import run_support_transfer as runner
    import support_transfer as support
    from sklearn.model_selection import StratifiedKFold

    q = runner.queue
    rows = []
    for num, name, size, pin in zip([78, 90], ['nested-refit', 'support-transfer'], [1541, 1551], PINS[host]):
        folder = stage.with_name(name + '-20261222')
        assert (folder / 'QUEUE_FINISHED').exists() and q.sha(folder / 'manifest.json') == pin
        assert q.verify(folder) == size
        plan = json.loads((folder / 'protocol.json').read_text())
        assert plan['hypothesis'] == f'H{num}' and plan['seed'] == 104732
        for t in plan['tasks']:
            if t['host'] != host:
                continue
            for fold in plan['folds']:
                for part in (range(3) if num == 78 else [0]):
                    job = dict(task=t['name'], suite=t['suite'], fold=fold, seed=104732,
                               side=f'nested{part}' if num == 78 else 'support')
                    if num == 78:
                        job['part'] = part
                    run = folder / 'jobs' / q.run_name(job)
                    assert (run / 'COMPLETE').exists() and json.loads((run / 'STARTED').read_text())['job'] == job
                    path = run / 'evidence'
                    with np.load(path / 'partition.npz') as data:
                        y = data['y']
                        splitter = StratifiedKFold(plan['inner_folds'], shuffle=True, random_state=plan['split_seed'])
                        train, assess = list(splitter.split(np.zeros(len(y)), y))[part]
                        assert np.array_equal(data['train'], train) and np.array_equal(data['assess'], assess)
                    pilots = {}
                    for arm, params in support.leaf.BASE_SETTINGS(len(train), len(np.unique(y))).items():
                        rec = json.loads((path / f'{arm}.json').read_text())
                        curve = json.loads((path / f'{arm}-curve.json').read_text())
                        it = rec['rounds']
                        assert rec['params'] == params and rec['seed'] == 104732
                        assert 1 <= it <= len(curve) <= 100 and all(math.isfinite(x) and x > 0 for x in curve)
                        if pilots:
                            assert rec['split'] == split
                        split = rec['split']
                        pilots[arm] = dict(rate=params['learning_rate'], retained=it,
                                           budget=len(curve), validation=curve[it - 1])
                    rows.append(dict(panel=num, task=t['name'], fold=fold, part=part, split=split, pilots=pilots))
    return dict(host=host, pins=PINS[host], rows=rows)


def choose(pilots, conditional):
    assert set(pilots) in ({'control'}, {'control', 'adaptive'})
    for arm, p in pilots.items():
        assert set(p) == {'rate', 'retained', 'budget', 'validation'}
        assert 1 <= p['retained'] <= p['budget'] <= 100
        assert p['validation'] > 0 and math.isfinite(p['validation'])
        assert p['rate'] in ([.1] if arm == 'control' else [.075, .15, .2])
    ref = pilots['control']
    alt = pilots.get('adaptive')
    if alt is None or (conditional and (ref['retained'] == 100) != (alt['rate'] > .1)):
        return 'control', False
    return ('adaptive' if alt['validation'] < ref['validation'] else 'control'), True


def evaluate(pairs, conditional):
    from summarize_rate_transfer import aggregate

    spent = defaultdict(int)
    losses = defaultdict(lambda: [0., 0.])
    extra = selected = wins = 0
    switches = []
    for p, r in pairs:
        assert r['status'] == 'valid' and p['split'] == r['splits']['']
        pilots, cells = p['pilots'], r['cells']
        assert ('adaptive' in pilots) == ('adaptive' in cells)
        for arm, meta in pilots.items():
            first, final = cells[arm], cells[arm + '_refit']
            assert first['rate'] == final['rate'] == meta['rate']
            assert first['rounds'] == final['budget'] == meta['retained']
            assert first['budget'] == meta['budget']
        chosen, paid = choose(pilots, conditional)
        extra += paid
        control, candidate = cells['control_refit'], cells[chosen + '_refit']
        if chosen == 'adaptive':
            selected += 1
            wins += candidate['loss'] < control['loss']
            switches.append([p['task'], p['fold'], p['part']])
        for prefix, refit, additional in [('base', control, False), ('choice', candidate, paid)]:
            rounds = refit['budget'] + pilots['control']['budget']
            if additional:
                rounds += pilots['adaptive']['budget']
            spent[prefix + '_rounds'] += rounds
            spent[prefix + '_trees'] += rounds * (r['k'] if r['k'] > 2 else 1)
        totals = losses[p['task'], p['fold']]
        for i, out in enumerate([candidate, control]):
            totals[i] += r['assess'] * out['loss']
    result = aggregate({key: a / b for key, (a, b) in losses.items()})
    return dict(extra_pilots=extra, choices=selected, improved_choices=wins, costs=dict(spent),
                switches=switches, result=result, quality=(result['n'] == 38 and result['value'] <= .99
                and result['wins'] > result['losses'] and max(result['tasks'].values()) <= 1.02))


def summarize(root):
    from summarize_nested_refit import summarize as check78
    from summarize_support_transfer import summarize as check90

    assert not check78(root)['incomplete'] and check90(root)['valid'] == 342
    panels = {78: [], 90: []}
    for host in PINS:
        def read(n):
            return json.loads((root / f'h{n}-{host}.json').read_text())

        data = read(103)
        assert data['host'] == host and data['pins'] == PINS[host]
        rows = {(78, r['job']['task'], 3, r['job']['part']): r for r in read(78)['results']}
        rows.update({(90, t, f['fold'], 0): r for f in read(90) for t, r in f['results'].items()})
        for p in data['rows']:
            key = p['panel'], p['task'], p['fold'], p['part']
            panels[key[0]].append((p, rows.pop(key)))
        assert not rows
    out = {}
    for panel, pairs in panels.items():
        assert len(pairs) == (114 if panel == 78 else 342)
        unrestricted, conditional = [evaluate(pairs, rule) for rule in (False, True)]
        conditional['fewer_rounds'] = conditional['costs']['choice_rounds'] < unrestricted['costs']['choice_rounds']
        out[str(panel)] = dict(h103=unrestricted, h104=conditional)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(summarize(Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'),
                     allow_nan=False, indent=2))
