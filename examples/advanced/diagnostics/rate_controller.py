"""Prepare a private copy of pinned codex-autoresearch with a fixed 50-trial horizon."""
import hashlib
from pathlib import Path
import sys


def prepare(source, target):
    """Defer success until trial 50. Keep validation, crash, metric and rollback semantics."""
    assert not target.exists()
    changes = {'autoresearch.py': ('retained_metric', 'iteration'),
               'autoresearch_core.py': ('metric', 'iterations')}
    target.mkdir(parents=True)
    for name in [*changes, 'autoresearch_report.py']:
        raw = (source/name).read_bytes()
        if name in changes:
            metric, count = changes[name]
            before = f'if target_reached({metric}, target, run["metric"]["direction"]):'.encode()
            after = (f'if (run["max_iterations"] != 50 or {count} >= 50) and '.encode()
                     + before[3:])
            assert raw.count(before) == 1
            raw = raw.replace(before, after)
        compile(raw, name, 'exec')
        with (target/name).open('xb') as f:
            f.write(raw)
        print(name, hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
