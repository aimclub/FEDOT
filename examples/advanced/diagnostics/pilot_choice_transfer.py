"""H106. Freeze full TRAIN choices separately from the descriptive H84 report."""
from collections import Counter
import json
import math
from pathlib import Path
import sys


def extract(stage, host):
    """Stopping curves only, no TEST labels, scores or refit losses."""
    import run_rate_transfer as runner
    queue = runner.queue
    plan = json.loads((stage / 'protocol.json').read_text())
    assert (stage / 'QUEUE_FINISHED').exists() and queue.verify(stage) == 1533
    rows = []
    for job in runner.jobs(plan, host):
        run = stage / 'jobs' / queue.run_name(job)
        assert (run / 'COMPLETE').exists() and json.loads((run / 'STARTED').read_text())['job'] == job
        path = run / 'evidence'
        pilots = {}
        for arm in ['combined', 'frozen']:
            if arm == 'frozen' and not (path / 'frozen.json').exists():
                continue
            rec = json.loads((path / f'{arm}.json').read_text())
            curve = json.loads((path / f'{arm}-curve.json').read_text())['valid_0']
            values, = curve.values()
            retained = rec['rounds']
            assert len(values) <= 100 and values.index(min(values)) + 1 == retained
            assert all(math.isfinite(x) and x > 0 for x in values)
            if arm == 'combined':
                split = rec['split']
            assert split == rec['split'] and rec['seed'] == 104732
            pilots[arm] = dict(retained=retained, rate=rec['params']['learning_rate'],
                               validation=values[retained - 1], budget=len(values))
        rows.append(dict(task=job['task'], fold=job['fold'], pilots=pilots, split=split))
    return dict(host=host, sha=queue.sha(stage / 'manifest.json'), rows=rows)


def decide(pilots, ref):
    from pilot_rate_choice import choose
    assert not ref['outer'] and pilots.keys() == {'combined', ref['export']}
    both, predictions = {}, {}
    for arm, p in pilots.items():
        cell = ref['cells'][arm]
        assert p['retained'] == cell['best'] == cell['retained']
        assert p['rate'] == cell['rate'] and p['budget'] == cell['paid']
        assert abs(p['validation'] - cell['loss']) < 1e-7
        if arm == 'frozen' and ref['classes'] >= 10 and p['rate'] > .1:
            continue
        name = 'control' if arm == 'combined' else 'adaptive'
        both[name] = p
        predictions[name] = dict(p, validation=cell['loss'])
    pick, extra = choose(both, True)
    assert (pick, extra) == choose(predictions, True)
    selected = 'frozen' if pick == 'adaptive' else 'combined'
    rounds = pilots['combined']['budget'] + pilots[selected]['retained']
    if extra:
        rounds += pilots['frozen']['budget']
    return dict(selected=selected, extra=extra, rounds=rounds)


def read(root, name):
    return json.loads((root / name).read_text())


def inputs(root):
    from summarize_rate_transfer import checked
    plan = read(root, 'h73-rate-transfer-plan.json')
    reports = [r for h in plan['hosts'] for r in read(root, f'h73-{h}.json')]
    return plan, checked(plan, reports, False)


def freeze(root):
    p, refs = inputs(root)
    pins = read(root, 'h84-full-train-transfer-plan.json')['h73_manifests']
    rows = []
    costs = Counter()
    for h, pin in zip(p['hosts'], pins):
        data = read(root, f'h106-{h}.json')
        assert data['host'] == h and data['sha'] == pin
        for row in data['rows']:
            task, fold = row['task'], row['fold']
            ref = refs.pop((task, fold))
            assert row['split'] == ref['split']
            decision = decide(row['pilots'], ref)
            rows.append(dict(task=task, fold=fold, **decision))
            costs['extra_pilots'] += decision['extra']
            costs['selected'] += decision['selected'] == 'frozen'
            count = ref['classes'] if ref['classes'] > 2 else 1
            base = ref['cells']['combined']
            for name, value in [('baseline', base['paid'] + base['retained']), ('choice', decision['rounds'])]:
                costs[name + '_rounds'] += value
                costs[name + '_trees'] += value * count
    assert not refs and len(rows) == 342
    return dict(costs=dict(costs), rows=rows)


def summarize(root):
    from summarize_full_train_transfer import index, pair
    from summarize_rate_transfer import aggregate, group

    decisions = read(root, 'h106-choices.json')
    assert decisions == freeze(root)
    plan, refs = inputs(root)

    def reports(prefix, n):
        return index([f for h in plan['hosts'] for f in read(root, f'{prefix}-{h}.json')], plan, n)

    stopped, refits = reports('h73-outer', 1533), reports('h84', 1550)
    all_scores = {key: pair(refs[key], stopped[key], refits[key]) for key in refs}
    selected = {(d['task'], d['fold']): ('trial48_refit' if d['selected'] == 'frozen' else 'constant_refit')
                for d in decisions['rows']}

    def compare(other):
        ratios, auc = {}, {}
        for key, scores in all_scores.items():
            first, second = scores[selected[key]], scores[other]
            ratios[key] = first['logloss'] / second['logloss']
            if refs[key]['classes'] == 2:
                auc[key] = second['competition'] - first['competition']
        return dict(logloss=aggregate(ratios), groups=group(ratios, refs),
                    binary_auc_delta=aggregate(auc, difference=True))

    return dict(costs=decisions['costs'], vs_constant=compare('constant_refit'),
                vs_trial48=compare('trial48_refit'), vs_stopped=compare('constant_stopped'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(__file__).resolve().parents[3] / 'docs/source/benchmarks'
    operation = {'freeze': freeze, 'summary': summarize}[sys.argv[1]]
    print(json.dumps(operation(root), allow_nan=False, indent=2))
