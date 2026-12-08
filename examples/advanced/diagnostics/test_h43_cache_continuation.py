from pathlib import Path
import pytest
from examples.advanced.diagnostics.h43_cache_continuation import (
    cache_inventory, clean_cache, remaining_jobs, infrastructure_error,
)
from examples.advanced.diagnostics.run_quantile_full_benchmark import jobs, run_name


def test_exclude_every_existing_job_preserve_order(tmp_path):
    plan = dict(tasks=[dict(name=f'task{i}', suite='small') for i in range(39)], folds=list(range(10)))
    q = jobs(plan, 'ruthenium')
    (tmp_path / 'jobs').mkdir()
    for i, marker in [(0, 'COMPLETE'), (1, 'FAILED'), (3, 'STARTED')]:
        d = tmp_path / 'jobs' / run_name(q[i]); d.mkdir(); (d / marker).touch()
    assert remaining_jobs(plan, 'ruthenium', tmp_path) == [j for i, j in enumerate(q) if i not in (0, 1, 3)]
    extra = tmp_path / 'previous'; (extra / 'jobs' / run_name(q[2])).mkdir(parents=True)
    assert remaining_jobs(plan, 'ruthenium', tmp_path, [extra]) == q[4:]
    (tmp_path / 'jobs' / 'unknown').mkdir()
    with pytest.raises(ValueError):
        remaining_jobs(plan, 'ruthenium', tmp_path)


def test_only_cache_deleted_results_unchanged(tmp_path):
    run = tmp_path / 'jobs' / 'one'; (run / 'cache' / 'nested').mkdir(parents=True)
    (run / 'cache' / 'nested' / 'db').write_bytes(b'12345')
    (run / 'results').mkdir(); (run / 'results' / 'prediction').write_bytes(b'keep')
    (run / 'run.log').write_text('keep log')
    assert cache_inventory(tmp_path, run) == [dict(path=str(Path('nested') / 'db'), bytes=5)]
    assert clean_cache(tmp_path, run)['logical_bytes'] == 5
    assert not (run / 'cache').exists()
    assert (run / 'results' / 'prediction').read_bytes() == b'keep'
    assert (run / 'run.log').read_text() == 'keep log'


def test_reject_outside_path_and_cache_file(tmp_path):
    with pytest.raises(ValueError):
        clean_cache(tmp_path, tmp_path / 'outside')
    run = tmp_path / 'jobs' / 'one'; run.mkdir(parents=True); (run / 'cache').write_text('not a directory')
    with pytest.raises(ValueError):
        clean_cache(tmp_path, run)


@pytest.mark.skipif(__import__('os').name == 'nt', reason='Host POSIX link contract')
def test_reject_symlink_before_deletion(tmp_path):
    run = tmp_path / 'jobs' / 'one'; (run / 'cache').mkdir(parents=True)
    outside = tmp_path / 'retained'; outside.write_text('keep')
    (run / 'cache' / 'link').symlink_to(outside)
    with pytest.raises(ValueError):
        clean_cache(tmp_path, run)
    assert outside.read_text() == 'keep'


@pytest.mark.parametrize('message', ['Disk quota exceeded', 'No space left on device', 'NoResultError: locking protocol'])
def test_storage_failure_stops_immediately(message):
    assert infrastructure_error(message)
    assert not infrastructure_error('model failed to converge')


@pytest.mark.skipif(__import__('os').name == 'nt', reason='Host POSIX queue lock')
@pytest.mark.parametrize('storage_error', [False, True])
def test_queue_cleans_after_exit_and_never_retries(tmp_path, monkeypatch, storage_error):
    import json
    from examples.advanced.diagnostics import h43_cache_continuation as module
    root = tmp_path / 'root'; parent = root / 'experiments/pr1467-diagnostics-20261109'
    old = parent / 'old'; stage = parent / 'new'
    old.mkdir(parents=True); stage.mkdir(); (old / 'jobs').mkdir()
    (old / 'manifest.json').write_text('{}')
    queue = [dict(task=f'task{i}', suite='small', fold=0, side='candidate', seed=104729) for i in range(2)]
    (stage / 'protocol.json').write_text('{}')
    (stage / 'continuation.json').write_text(json.dumps(dict(original_stage=str(old),
        original_manifest_sha=module.sha(old / 'manifest.json'), jobs=queue, count=2)))
    monkeypatch.setattr(module, 'remaining_jobs', lambda *args: queue)
    monkeypatch.setattr(module, 'verify', lambda *args: None)
    state = dict(alive=False, launches=0)
    def idle(*args):
        assert not state['alive']
    monkeypatch.setattr(module, 'assert_idle', idle)
    class Process:
        pid = 123456
        def __init__(self, args, **kwargs):
            state['alive'] = True; state['launches'] += 1
            run = Path(args[args.index('-o') + 1]).parent
            (run / 'cache' / 'db').write_bytes(b'cache')
            (run / 'results').mkdir(); (run / 'results' / 'retained').write_bytes(b'prediction')
            assert kwargs['env']['OMP_NUM_THREADS'] == '8'
            assert '--extra=f._quantile_logit=true' in args
        def wait(self, timeout):
            assert timeout == 3900
            state['alive'] = False
            return 0
    monkeypatch.setattr(module.subprocess, 'Popen', Process)
    def validate_fake(run):
        assert not state['alive'] and (run / 'cache' / 'db').exists()
        if storage_error:
            raise OSError(122, 'Disk quota exceeded')
        return dict(valid=True)
    monkeypatch.setattr(module, 'validate', validate_fake)
    if storage_error:
        with pytest.raises(RuntimeError, match='Infrastructure failure'):
            module.main(root, stage, 'ruthenium')
        assert state['launches'] == 1 and not (stage / 'QUEUE_FINISHED').exists()
    else:
        module.main(root, stage, 'ruthenium')
        assert state['launches'] == 2 and (stage / 'QUEUE_FINISHED').exists()
    for run in (stage / 'jobs').iterdir():
        assert not (run / 'cache').exists()
        assert (run / 'cache-inventory.json').exists() and (run / 'CACHE_REMOVED').exists()
        assert (run / 'results' / 'retained').read_bytes() == b'prediction'
