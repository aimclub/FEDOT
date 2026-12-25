"""Verify the frozen H155 shard, run it once, then replace this process with its auditor."""
import json
import os
from pathlib import Path
import sys

from run_h155 import HOSTS, main
from run_quantile_full_benchmark import save, sha, verify


def worker(stage, host, pin):
    if not __debug__ or host not in HOSTS or stage != Path.cwd().resolve():
        raise ValueError('Invalid worker settings')
    if any((stage / name).exists() for name in (
            'STARTED', 'jobs', 'QUEUE_FINISHED', 'QUEUE_FAILED', 'terminal-audit.json')):
        raise FileExistsError('Refusing to repeat a shard')
    manifest = stage / 'manifest.json'
    if sha(manifest) != pin or json.loads(manifest.read_bytes())['host'] != host:
        raise ValueError('Wrong host or manifest')
    verify(stage)
    try:
        main(stage.parents[2], stage, host)
    except BaseException as exc:
        if not (stage / 'QUEUE_FAILED').exists():
            save(stage / 'QUEUE_FAILED', dict(error=repr(exc)))
        raise
    assert (stage / 'QUEUE_FINISHED').is_file() and sha(manifest) == pin
    verify(stage)
    os.execv(sys.executable, [sys.executable, '-B', str(stage / 'audit_h155.py'), host, pin])


if __name__ == '__main__':
    worker(Path.cwd().resolve(), *sys.argv[1:])
