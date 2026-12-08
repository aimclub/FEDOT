"""H43 storage-only continuation: never repeat an existing job directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from examples.advanced.diagnostics.run_quantile_full_benchmark import (
    HOSTS, command, jobs, run_name, save, sha, validate, verify,
)


def remaining_jobs(plan, host, old_stage, excluded_stages=()):
    queue = jobs(plan, host)
    known = {run_name(j) for j in queue}
    present = {p.name for previous in [old_stage, *excluded_stages]
               for p in (previous / 'jobs').iterdir()}
    if not present <= known:
        raise ValueError('Unexpected original job directory')
    # Exclude every existing path, including prelaunch and failed jobs.
    return [j for j in queue if run_name(j) not in present]


def cache_inventory(stage, run):
    stage, run = Path(stage).absolute(), Path(run).absolute()
    if stage.resolve() != stage or run.parent != stage / 'jobs':
        raise ValueError('Run is outside the exact stage jobs directory')
    if run.is_symlink() or run.resolve() != run:
        raise ValueError('Linked run or parent')
    cache = run / 'cache'
    if not cache.exists():
        return []
    if cache.is_symlink() or not cache.is_dir() or cache.resolve() != cache:
        raise ValueError('Cache is not an ordinary directory')
    device = cache.stat().st_dev
    entries = []
    for base, directories, files in os.walk(cache, followlinks=False):
        for name in directories + files:
            path = Path(base) / name
            if path.is_symlink() or path.stat().st_dev != device:
                raise ValueError('Linked entry or mounted filesystem in cache')
            if not (path.is_dir() or path.is_file()):
                raise ValueError('Special file in cache')
            if path.is_file():
                stat = path.stat()
                entries.append(dict(path=str(path.relative_to(cache)), bytes=stat.st_size))
    return sorted(entries, key=lambda x: x['path'])


def clean_cache(stage, run):
    entries = cache_inventory(stage, run)
    cache = run / 'cache'
    if cache.exists():
        shutil.rmtree(cache)
    return dict(job=run.name, files=len(entries), logical_bytes=sum(x['bytes'] for x in entries), entries=entries)


def assert_idle(stage):
    from examples.advanced.diagnostics.run_followup import check_idle
    check_idle()
    # Also detect orphan optimizer workers whose argv does not name exec.py.
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            env = (p / 'environ').read_bytes().split(b'\0')
            paths = [v for v in env if v.startswith(b'PYTHONPATH=')]
            if any(str(stage).encode() in v for v in paths):
                raise RuntimeError('Stage process still alive: ' + p.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass


def environment(root, stage):
    env = os.environ.copy()
    env.pop('FEDOT_OPERATION_DEFAULTS_OVERLAY', None)
    cache = root.parent / '.cache/official-1h8c'
    env.update(PYTHONPATH=f'{stage}/vendor:{stage}/source:{stage}/harness',
               AMLB_PATH=str(stage / 'harness'), PYTHONDONTWRITEBYTECODE='1',
               TMPDIR=str(root / 'tmp'), TMP=str(root / 'tmp'), TEMP=str(root / 'tmp'),
               JOBLIB_TEMP_FOLDER=str(root / 'tmp'), XDG_CACHE_HOME=str(cache),
               XDG_CONFIG_HOME=str(cache / 'openml-config'), MPLCONFIGDIR=str(cache / 'matplotlib'),
               NUMBA_CACHE_DIR=str(cache / 'numba'))
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '8'
    return env


def infrastructure_error(message):
    return any(s in message.lower() for s in (
        'disk quota exceeded', 'no space left', 'locking protocol', 'no module named',
        'no such file or directory', 'connectionerror', 'authentication'))


def main(root, stage, host):
    import fcntl
    assert stage.resolve().parent == root.resolve() / 'experiments/pr1467-diagnostics-20261109'
    spec = json.loads((stage / 'continuation.json').read_text())
    old = Path(spec['original_stage'])
    assert old.parent == stage.parent and old != stage
    previous = [Path(item['stage']) for item in spec.get('additional_exclusions', [])]
    assert len(set([old, stage, *previous])) == 2 + len(previous)
    assert all(p.parent == stage.parent for p in previous)
    with (root / 'experiments/pr1467-followup-host.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_idle(old); assert_idle(stage); verify(old); verify(stage)
        assert sha(old / 'manifest.json') == spec['original_manifest_sha']
        for item, path in zip(spec.get('additional_exclusions', []), previous):
            assert_idle(path); verify(path)
            assert sha(path / 'manifest.json') == item['manifest_sha']
        plan = json.loads((stage / 'protocol.json').read_text())
        queue = remaining_jobs(plan, host, old, previous)
        assert queue == spec['jobs'] and len(queue) == spec['count']
        save(stage / 'STARTED', dict(pid=os.getpid(), host=host, jobs=len(queue),
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        (stage / 'jobs').mkdir()
        completed = failed = 0
        for job in queue:
            verify(stage); assert_idle(stage)
            name = run_name(job)
            assert '/' not in name and '\\' not in name and '..' not in name
            assert not (old / 'jobs' / name).exists()
            assert all(not (p / 'jobs' / name).exists() for p in previous)
            run = stage / 'jobs' / name
            run.mkdir(); (run / 'cache').mkdir(); (run / 'evidence').mkdir()
            args = command(root, stage, run, job)
            save(run / 'STARTED', dict(job=job, command=args,
                 utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            start = time.monotonic()
            with (run / 'run.log').open('x') as log:
                p = subprocess.Popen(args, cwd=stage, env=environment(root, stage), stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
                timed = False
                try:
                    code = p.wait(timeout=3900)
                except subprocess.TimeoutExpired:
                    timed = True
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL); p.wait()
                    code = p.returncode
            save(run / 'process.json', dict(pid=p.pid, exit_code=code, timed_out=timed,
                 seconds=time.monotonic() - start))
            error = ''
            try:
                assert code == 0 and not timed
                save(run / 'COMPLETE', validate(run)); completed += 1
            except Exception as exc:
                error = repr(exc)
                save(run / 'FAILED', dict(error=error)); failed += 1
            assert_idle(stage)
            inventory = cache_inventory(stage, run)
            save(run / 'cache-inventory.json', inventory)
            cleanup = clean_cache(stage, run)
            cleanup.pop('entries')
            save(run / 'CACHE_REMOVED', cleanup)
            save(stage / f'progress-{completed + failed:03d}.json',
                 dict(completed=completed, failed=failed, total=len(queue)))
            if infrastructure_error(error):
                raise RuntimeError('Infrastructure failure; stop without retries: ' + error)
        save(stage / 'QUEUE_FINISHED', dict(completed=completed, failed=failed,
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--host', choices=HOSTS, required=True)
    a = p.parse_args()
    try:
        main(a.root, a.stage, a.host)
    except BaseException as exc:
        if not (a.stage / 'QUEUE_FAILED').exists():
            save(a.stage / 'QUEUE_FAILED', dict(error=repr(exc)))
        raise
