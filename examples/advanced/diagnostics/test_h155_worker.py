import pytest

import h155_worker as worker


def test_exclusive_launch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stage = tmp_path.resolve()
    worker.save(stage/'manifest.json', dict(preflight_passed=True, files={}, host='copper'))
    pin = worker.sha(stage/'manifest.json')
    calls = []

    def run(root, folder, name):
        assert root == stage.parents[2] and folder == stage and name == 'copper'
        worker.save(folder/'QUEUE_FINISHED', {})

    monkeypatch.setattr(worker, 'main', run)
    monkeypatch.setattr(worker.os, 'execv', lambda command, args: calls.append(args))
    for host, digest in [('ruthenium', pin), ('copper', 'bad')]:
        with pytest.raises(ValueError):
            worker.worker(stage, host, digest)
    worker.worker(stage, 'copper', pin)
    with pytest.raises(FileExistsError):
        worker.worker(stage, 'copper', pin)
    assert [args[2:] for args in calls] == [[str(stage/'audit_h155.py'), 'copper', pin]]


def test_failed_queue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stage = tmp_path.resolve()
    worker.save(stage/'manifest.json', dict(preflight_passed=True, files={}, host='copper'))

    def fail(*args):
        raise RuntimeError('synthetic failure')

    monkeypatch.setattr(worker, 'main', fail)
    with pytest.raises(RuntimeError, match='synthetic failure'):
        worker.worker(stage, 'copper', worker.sha(stage/'manifest.json'))
    assert (stage/'QUEUE_FAILED').is_file()
    assert not (stage/'QUEUE_FINISHED').exists()
