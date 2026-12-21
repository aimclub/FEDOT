"""Descriptive lookup only. H62 choices are frozen before joining H60 outer scores."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from transfer_capacity import PINS, REPORTS, paired

LOCK = 'a85db99d1d18711eb0459842aa5dc47df5e9c8e56a5f17c6b6cd7156080d361a'


def report(locked, records):
    assert locked.keys() == records.keys()
    rows = {}
    for task, row in locked.items():
        src = records[task]
        assert row['metric'] == src['metric']
        assert row['choices']['transfer'] in row['menu']
        assert row['choices']['base'] == src['choice']['default']
        assert row['choices']['six'] == src['choice']['selected']
        values = {k: src['scores'][row['choices'][k]] for k in ('transfer', 'base', 'six')}
        assert all(math.isfinite(x) for x in values.values())
        rows[task] = dict(metric=row['metric'], scores=values)
    stats = {}
    for control in ('base', 'six'):
        stats[control] = {}
        for metric in ('1-auc', 'logloss'):
            s = paired(rows, 'transfer', control, metric)
            s.pop('passed')
            stats[control][metric] = s
    return dict(train_sha=LOCK, descriptive_outer=stats, tasks=rows)


if __name__ == '__main__':
    raw = (REPORTS/'h62-transfer-train.json').read_text(encoding='utf8')
    assert sha256(raw.encode()).hexdigest() == LOCK
    locked = json.loads(raw)['tasks']
    records = {}
    for host, digest in PINS.items():
        raw = (REPORTS/f'h60-{host}.json').read_text(encoding='utf8')
        assert sha256(raw.encode()).hexdigest() == digest
        for name, row in json.loads(raw)['results'].items():
            if row['status'] == 'valid':
                assert name not in records
                records[name] = row
    result = report(locked, records)
    with Path(sys.argv[1]).open('x', encoding='utf8', newline='\n') as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print(result['descriptive_outer'])
