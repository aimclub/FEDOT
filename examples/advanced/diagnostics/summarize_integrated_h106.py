"""Separate summaries for H116 external scores and H117 TRAIN assessment."""
import json
from pathlib import Path
from statistics import median
import sys

from run_integrated_h106 import jobs, queue
from summarize_rate_transfer import aggregate


def summarize(plan, reports):
    rows = {}
    assert len(reports) == 3 and {r['host'] for r in reports} == set(queue.HOSTS)
    for report in reports:
        assert report['verified'] == 1544
        expected = jobs(plan, report['host'])
        assert len(expected) == len(report['records'])
        for j, r in zip(expected, report['records']):
            assert all(r[k] == v for k, v in j.items())
            rows.setdefault((j['task'], j['fold']), {})[j['side']] = r
    assert len(rows) == 390
    ratios, binary, multi, auc, times, failures = {}, {}, {}, {}, {}, []
    resources = {arm: [] for arm in ['baseline', 'candidate']}
    for key, pair in rows.items():
        a, b = pair['baseline'], pair['candidate']
        if a['status'] != 'valid' or b['status'] != 'valid':
            failures.append([*key, a['status'], b['status']])
            continue
        assert all(a[t] == b[t] for t in ('n', 'k', 'metric', 'label_sha', 'split', 'train_sha', 'rows'))
        assert 0 < a['logloss'] and 0 < b['logloss']
        ratios[key] = b['logloss']/a['logloss']
        if a['k'] == 2:
            binary[key] = ratios[key]
            auc[key] = b['score']-a['score']
        else:
            multi[key] = ratios[key]
        times[key] = b['duration']/a['duration']
        for arm in resources:
            resources[arm].append(pair[arm])
    primary = aggregate(ratios)
    totals = {arm: dict(seconds=sum(r['duration'] for r in batch),
                        training=sum(r['train'] for r in batch),
                        wall=sum(r['wall'] for r in batch),
                        median_seconds=median(r['duration'] for r in batch),
                        rounds=sum(r['evaluated']+int(arm == 'candidate')*r['final'] for r in batch))
              for arm, batch in resources.items()}
    candidate = resources['candidate']
    return dict(valid_jobs=sum(r['status'] == 'valid' for pair in rows.values() for r in pair.values()),
                incomplete=failures, logloss=primary, binary_loss=aggregate(binary),
                multiclass_loss=aggregate(multi), auc_change=aggregate(auc, True),
                amlb_duration=aggregate(times), costs=totals, passed=not failures and primary['value'] <= .99,
                second_pilot=sum(r['pilots'] == 2 for r in candidate),
                changed=sum(r['rate'] != .1 for r in candidate),
                shortened=sum(r['retained'] != r['final'] for r in candidate))


def training(plan, reports):
    from run_adaptive_leaf_joint import jobs as batches
    ratios = {}
    fits = 0
    pilots = {a: 0 for a in ('plain', 'joint')}
    switched = pilots.copy()
    rounds = pilots.copy()
    assert {r['host'] for r in reports} == set(queue.HOSTS)
    for report in reports:
        assert [r['job'] for r in report['records']] == batches(plan, report['host'])
        for r in report['records']:
            if r['status'] != 'valid':
                continue
            fits += r['fits']
            j, arms = r['job'], r['results']
            key = j['task'], j['fold']
            assert key not in ratios
            ratios[key] = arms['joint']['loss']/arms['plain']['loss']
            for name, result in arms.items():
                extra = result['extra']
                pilots[name] += int(bool(extra))
                switched[name] += int(result['rate'] != .1)
                rounds[name] += result['initial']['budget'] + (extra or {}).get('budget', 0) + result['horizon']
    assert fits == 4*len(ratios)+sum(pilots.values())
    result = aggregate(ratios)
    passed = (len(ratios) == 45 and result['value'] <= .99 and result['wins'] > result['losses']
              and max(result['tasks'].values()) <= 1.02)
    return dict(train_loss=result, fits=fits, second_pilots=pilots, switches=switched, rounds=rounds, passed=passed)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    for number, name, function in [(116, 'integrated-h106', summarize), (117, 'adaptive-leaf-joint', training)]:
        if str(number) != sys.argv[2]:
            continue
        plan = json.loads((folder/f'h{number}-{name}-plan.json').read_text())
        data = [json.loads((folder/f'h{number}-{h}.json').read_text()) for h in queue.HOSTS]
        with (folder/f'h{number}-summary.json').open('x') as out:
            json.dump(function(plan, data), out, indent=2, allow_nan=False)
