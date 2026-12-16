"""H49. Matched comparisons of retained descendant exposure within one batch."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def classify(a, b):
    # a is the last parent. Require a strict difference on the primary score.
    return 'stronger' if a[0] < b[0] else 'weaker' if a[0] > b[0] else 'tie'


def collect():
    jobs = {j['job']: j for j in json.loads((ROOT/'ledger.json').read_text())}
    current = None
    for row in json.loads((ROOT/'lineage.json').read_text()):
        j = jobs[row['job']]
        if current != j['job']:
            current = j['job']
            path, = (ROOT.parent/j['stage']/'jobs'/current).glob('results/*/info/**/history.json')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == j['history_sha']
            history = json.loads(path.read_bytes())
            pool = {i['uid']: i['fitness']['_values'] for i in history['individuals_pool']}
        g, = [g for g in history['_generations'] if g['generation_num'] == row['gen']
              and g['label'] in ('extended_initial_assumptions', '')]
        ids = g['data']
        assert len(ids) >= 2 and ids[-1] == row['tail'] and len(ids) % 2 == int(row['odd'])
        tail, adjacent = ids[-1], ids[-2]
        assert row['descendant'] == (tail in row['parents_reached'])
        assert row['previous_in_pair'] == (adjacent in row['parents_reached'])
        assert not row['unresolved']
        yield dict(task=j['task'], job=current, gen=row['gen'], complete=j['complete'],
                   odd=row['odd'], rank=classify(pool[tail], pool[adjacent]),
                   tail=row['descendant'], adjacent=row['previous_in_pair'])


def group(rows):
    return [len(rows), sum(i['tail'] for i in rows), sum(i['adjacent'] for i in rows),
            sum(i['tail'] and not i['adjacent'] for i in rows),
            sum(i['adjacent'] and not i['tail'] for i in rows)]


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    rows = list(collect())
    if sys.argv[1:] == ['run']:
        with (ROOT/'result.json').open('x') as out:
            json.dump(rows, out)
    elif sys.argv[1:] == ['audit']:
        assert json.loads((ROOT/'result.json').read_text()) == rows
    else:
        raise ValueError('run or audit')
    for odd in [True, False]:
        for rank in ['stronger', 'weaker', 'tie']:
            sample = [i for i in rows if i['odd'] == odd and i['rank'] == rank]
            print(odd, rank, group(sample), group([i for i in sample if i['complete']]))
            if odd and rank == 'stronger':
                for task in sorted({i['task'] for i in rows}):
                    print(task, group([i for i in sample if i['task'] == task]))
