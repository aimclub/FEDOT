"""H44. Read only composition history and operation events from frozen H43."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

TASKS = {'ruthenium': ('Shuttle', 'vehicle'), 'copper': ('Jannis', 'Volkert', 'fabert', 'segment')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(ind):
    nodes = ind['graph']['operator']['_nodes']
    by_id = {n['uid']: n for n in nodes}
    roots = set(by_id).difference(p for n in nodes for p in n['_nodes_from'])
    if len(roots) != 1 or len(nodes) != len(by_id):
        raise ValueError('ambiguous DAG')
    root = roots.pop()
    def kind(n):
        return n['content']['name'].split('/')[0]
    signatures = set()
    for n in nodes:
        if kind(n) == 'logit' and len(n['_nodes_from']) == 1:
            parent = by_id[n['_nodes_from'][0]]
            if kind(parent) == 'scaling' and not parent['_nodes_from']:
                signatures.add(json.dumps([v['content'].get('params') or {} for v in (n, parent)],
                                           sort_keys=True))
    return kind(by_id[root]), len(nodes), signatures


def analyse(x):
    objective = x['_objective']
    if objective['is_multi_objective'] or objective['metric_names'] != ['neg_log_loss', 'node_number']:
        raise ValueError('different objective')
    pool = {i['uid']: i for i in x['individuals_pool']}
    if len(pool) != len(x['individuals_pool']):
        raise ValueError('duplicate uid')
    scores, linear, nested, archive = {}, {}, set(), []
    generations = 0
    missing = set()
    for idx, g in enumerate(x['_generations']):
        if g['label'] == 'final_choices':
            winner, = g['data']
            if winner not in scores or x['archive_history'][idx] != [winner]:
                raise ValueError('unverified final UID')
            break
        if g['label'] not in ('initial_assumptions', 'extended_initial_assumptions', ''):
            raise ValueError('unexpected generation')
        generations += int(g['label'] == '')
        for uid in g['data']:
            ind = pool[uid]
            values = ind['fitness']['_values']
            if values[0] is None or not all(map(math.isfinite, values)):
                missing.add(uid)
                continue
            if len(values) != 2:
                raise ValueError('fitness shape')
            scores[uid] = tuple(values)
            _, size, signatures = describe(ind)
            if size == 2 and signatures:
                linear[uid], = signatures
            elif size > 2:
                nested.update(signatures)
        archive.extend(x['archive_history'][idx])
    else:
        raise ValueError('no final selection')
    best = min(scores.values())
    top = min((scores[u] for u in linear), default=None)
    default = {scores[u][0] for u in linear if linear[u] == '[{}, {}]'}
    return dict(generations=generations, valid=len(scores), unscored=len(missing),
                winner=describe(pool[winner])[0], final=scores[winner], minimum=best,
                exact_min=scores[winner] == best, linear_count=len(linear), best_linear=top,
                linear_led=bool(set(archive) & linear.keys()), linear_won=winner in linear,
                linear_better=top is not None and top < scores[winner],
                embedded=bool(nested), shared_params=bool(nested.intersection(linear.values())),
                default_linear=sorted(default))


def collect(host, stages):
    for task in TASKS[host]:
        for fold in range(10):
            for arm in ('baseline', 'candidate'):
                jobs = [j for s in stages for j in (s/'jobs').glob(f'*.{task}.fold{fold}.{arm}')]
                job, = jobs
                row = dict(task=task, fold=fold, arm=arm, job=job.name, stage=job.parent.parent.name,
                           complete=(job/'COMPLETE').exists())
                paths = list(job.glob('results/*/info/**/history.json'))
                if paths:
                    path, = paths
                    row.update(history_sha=sha(path), **analyse(json.loads(path.read_bytes())))
                events = job/'evidence/operations.jsonl'
                if events.exists():
                    row.update(events_sha=sha(events),
                               active=sum(e['status'] == 'complete' and bool(e.get('active'))
                                          for e in map(json.loads, events.read_text().splitlines())))
                yield row


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    started = time.monotonic()
    protocol = json.loads((here/'protocol.json').read_bytes())
    rows = list(collect(protocol['host'], [here.parent/n for n in protocol['stages']]))
    data = json.dumps(rows, sort_keys=True, allow_nan=False, indent=2)
    if sys.argv[1:] == ['audit']:
        if data != (here/'ledger.json').read_text():
            raise ValueError('audit mismatch')
        print('exact', len(rows), sha(here/'ledger.json'))
    elif sys.argv[1:] == ['collect']:
        with (here/'ledger.json').open('x') as out:
            out.write(data)
        print(len(rows), time.monotonic()-started)
    else:
        raise ValueError('collect or audit')
