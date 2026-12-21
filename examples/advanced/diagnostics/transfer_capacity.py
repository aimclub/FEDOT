"""H62. Leave one task out when choosing a three-configuration single-model menu."""
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sys

from summarize_stack_capacity import paired

REPORTS = Path(__file__).resolve().parents[3]/'docs/source/benchmarks'
BASE = ('catboost', 'lgbm', 'xgboost')
ARMS = BASE + tuple(n+'_l2' for n in BASE)
PINS = {
    'ruthenium': 'f5cee67f5c9b5b213c39264fabf71f08344f0ab81856760f44ed5243f1d38cd9',
    'copper': '0c142cd42abfc87ca6a28a202f487e2ea619d8e4452bddeb1fd892db48d61511',
    'dysprosium': '05391af66dd22eabb2e4de6152e71e7f1542d1bb033e33f8db37e6361e99af68',
}


def project(row):
    # The top-level scores are external and must never enter the replay.
    scores = row['choice']['scores']
    assert set(scores) == set(ARMS) and all(math.isfinite(v) and v >= 0 for v in scores.values())
    return row['metric'], {a: scores[a] for a in ARMS}


def read_train():
    tasks = {}
    for host, digest in PINS.items():
        raw = (REPORTS/f'h60-{host}.json').read_text(encoding='utf8')
        assert sha256(raw.encode()).hexdigest() == digest
        data = json.loads(raw)
        assert data['host'] == host and data['verified'] == 1510
        for task, row in data['results'].items():
            if row['status'] == 'valid':
                assert task not in tasks
                tasks[task] = project(row)
    assert len(tasks) == 36
    assert sum(m == '1-auc' for m, _ in tasks.values()) == 22
    assert sum(m == 'logloss' for m, _ in tasks.values()) == 14
    return tasks


def shortlist(tasks, target):
    metric = tasks[target][0]
    others = [scores for t, (m, scores) in tasks.items() if t != target and m == metric]
    assert others

    def cost(menu):
        return sum(sum(x < min(s[a] for a in menu) for x in s.values()) for s in others)

    return min(combinations(ARMS, 3), key=cost)


def replay(tasks):
    rows = {}
    for task, (metric, scores) in tasks.items():
        menu = shortlist(tasks, task)
        choices = {k: min(names, key=scores.get)
                   for k, names in [('base', BASE), ('transfer', menu), ('six', ARMS)]}
        rows[task] = dict(metric=metric, menu=list(menu), choices=choices,
                          scores={k: scores[v] for k, v in choices.items()})
    stats = {m: paired(rows, 'transfer', 'base', m) for m in ('1-auc', 'logloss')}
    for metric, stat in stats.items():
        same = [r['scores'] for r in rows.values() if r['metric'] == metric]
        for key in ('transfer', 'base'):
            stat[key+'_hits'] = sum(s[key]-s['six'] <= 1e-8 for s in same)
    return dict(passed=all(s['passed'] for s in stats.values()), train_oof=stats, tasks=rows)


if __name__ == '__main__':
    result = replay(read_train())
    with Path(sys.argv[1]).open('x', encoding='utf8', newline='\n') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print(result['train_oof'])
