"""H155. Paired, bounded, sequential evolution with terminal job cache cleanup."""
import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

from h43_cache_continuation import assert_idle, cache_inventory, clean_cache, environment, infrastructure_error
from run_quantile_full_benchmark import HOSTS, run_name, save, validate, verify
from run_quantile_full_benchmark import command as base_command, jobs as base_jobs


def jobs(plan, host):
    assert plan['hypothesis'] == 'H155' and plan['seed_base'] == 105155
    assert len({t['openml_task_id'] for t in plan['tasks']}) == 39
    assert plan['constraint'] == '1h8c' and plan['threads'] == 8
    return [dict(j, seed=plan['seed_base'] + j['fold']) for j in base_jobs(plan, host)]


def scratch(stage, host):
    if host == 'copper':
        return Path('/dev/shm')/f'fedot-{stage.name}-{os.getuid()}'
    return stage


def command(root, stage, run, job):
    host = json.loads((stage/'STARTED').read_text())['host']
    cache = scratch(stage, host)/'jobs'/run.name/'cache'
    args = [s.replace('fedot.h43.', 'fedot.h155.') for s in base_command(root, stage, run, job)
            if not s.startswith(('--extra=f._quantile_logit', '--extra=f.cache_dir=',
                                 '--extra=f.logging_level=', '--logging='))]
    args.extend(['--logging=warning', '--extra=f.logging_level=30', f'--extra=f.cache_dir={cache}',
                 f'--extra=f.history_dir={cache/"generation-snapshots"}'])
    return args + ['--extra=f._quantile_logit=false',
                   '--extra=f._evolution_h106=' + str(job['side'] == 'candidate').lower(),
                   f'--extra=f._h106_evidence={run/"evidence"}']


def idle(stage):
    # Allow a just-terminated process group to finish exiting before cleanup.
    for attempt in range(31):
        try:
            assert_idle(stage)
            return
        except RuntimeError:
            if attempt == 30:
                raise
            time.sleep(1)


def main(root, stage, host):
    import fcntl
    assert stage.resolve().parent == root.resolve() / 'experiments/pr1467-diagnostics-20261109'
    if stage.name != 'evolution-h106-v2-20261225':
        raise ValueError('Unexpected stage')
    if (stage/'STARTED').exists() or (stage/'jobs').exists():
        raise FileExistsError('Refusing to restart a shard')
    with (root / 'experiments/pr1467-followup-host.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(stage)
        idle(stage)
        plan = json.loads((stage / 'protocol.json').read_text())
        queue = jobs(plan, host)
        space = scratch(stage, host)
        if space != stage:
            assert space.parent.resolve() == space.parent and os.access(space.parent, os.W_OK)
            space.mkdir(mode=0o700)
            (space/'jobs').mkdir()
        save(stage / 'STARTED', dict(pid=os.getpid(), host=host, jobs=len(queue),
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        (stage / 'jobs').mkdir()
        completed = failed = 0
        for job in queue:
            verify(stage); idle(stage)
            name = run_name(job)
            assert '/' not in name and '\\' not in name and '..' not in name
            run = stage / 'jobs' / name
            location = space/'jobs'/name
            if space != stage:
                assert shutil.disk_usage(space).free >= 6*1024**3
                location.mkdir()
            run.mkdir()
            (run/'evidence').mkdir()
            (location/'cache').mkdir()
            env = environment(root, stage)
            if space != stage:
                temp = location/'cache'/'transport'
                temp.mkdir()
                env.update(TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp), JOBLIB_TEMP_FOLDER=str(temp))
            args = command(root, stage, run, job)
            save(run / 'STARTED', dict(job=job, command=args,
                 utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            start = time.monotonic()
            with (run / 'run.log').open('x') as log:
                p = subprocess.Popen(args, cwd=stage, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
                timed = False
                try:
                    code = p.wait(timeout=3900)
                except subprocess.TimeoutExpired:
                    timed = True
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL); p.wait()
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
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
            idle(stage)
            inventory = cache_inventory(space, location)
            save(run / 'cache-inventory.json', inventory)
            cleanup = clean_cache(space, location)
            cleanup.pop('entries')
            save(run / 'CACHE_REMOVED', cleanup)
            if space != stage:
                location.rmdir()
            save(stage / f'progress-{completed + failed:03d}.json',
                 dict(completed=completed, failed=failed, total=len(queue)))
            if not error and not (run/'evidence/operations.jsonl').is_file():
                raise RuntimeError('Missing evolution observer')
            if infrastructure_error(error):
                raise RuntimeError('Infrastructure failure; stop without retries: ' + error)
        if space != stage:
            (space/'jobs').rmdir()
            space.rmdir()
        save(stage / 'QUEUE_FINISHED', dict(completed=completed, failed=failed,
             utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--host', choices=HOSTS, required=True)
    a = p.parse_args()
    try:
        if not __debug__:
            raise RuntimeError('Assertions required')
        main(a.root, a.stage, a.host)
    except BaseException as exc:
        if not (a.stage / 'QUEUE_FAILED').exists():
            save(a.stage / 'QUEUE_FAILED', dict(error=repr(exc)))
        raise
