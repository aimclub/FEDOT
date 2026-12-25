"""Read-only, bounded collection from the three H155 workers. Never starts training."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zlib

from run_h155 import HOSTS, save
from summarize_evolution_h106 import summarize


USERS = dict(zip(HOSTS, ('pshevchenko', 'valeryp', 'borisovau')))
FOLDER = 'experiments/pr1467-diagnostics-20261109/evolution-h106-v2-20261225'
READ_STATUS = """
import hashlib, json
from pathlib import Path
def read(name):return json.loads(Path(name).read_bytes())
mark=read('STARTED')
files=sorted(Path.cwd().glob('progress-*.json'))
last=read(files[-1]) if files else dict(completed=0,failed=0,total=260)
terminal=Path('QUEUE_FINISHED').is_file()
failed=Path('QUEUE_FAILED').is_file()
audit=Path('terminal-audit.json')
ready=False
if terminal and audit.is_file():
    try:
        ready=len(read(audit)['records'])==260
    except ValueError:
        pass
print(json.dumps(dict(host=mark['host'],pid=mark['pid'],alive=Path('/proc',str(mark['pid'])).exists(),
    manifest=hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest(),
    terminal=terminal,stopped=failed,ready=ready,**last)))
"""
READ_AUDIT = """
import base64, hashlib, zlib
from pathlib import Path
assert Path('QUEUE_FINISHED').is_file() and not Path('QUEUE_FAILED').exists()
raw=Path('terminal-audit.json').read_bytes()
print(hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw)).decode())
"""


def remote(host, script):
    root = f'/var/essdata/{USERS[host]}/fedot-amlb-official-1h8c'
    python = root + '/automlbenchmark/frameworks/FEDOT/venv/bin/python'
    command = f"cd {root}/{FOLDER} && {python} -B -c 'exec(bytes({list(script.encode())}))'"
    result = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                             '-File', 'D:/agents/server_deploy/inspect_official.ps1',
                             '-BenchmarkServer', host, '-RemoteCommand', command],
                            capture_output=True, timeout=120)
    if result.returncode:
        raise ConnectionError(host)
    return result.stdout.strip()


def snapshot(pins):
    rows = []
    for host in HOSTS:
        try:
            row = json.loads(remote(host, READ_STATUS))
            assert row['host'] == host and row['manifest'] == pins[host]
            assert row['total'] == 260 and 0 <= row['completed'] + row['failed'] <= 260
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            row = dict(host=host, unavailable=type(exc).__name__)
        rows.append(row)
    return rows


def receive(plan, pins, rows):
    if len(rows) != len(HOSTS) or any(
            not r.get('ready') or not r['terminal'] or r['stopped']
            or r['completed'] + r['failed'] != 260 or r['host'] != host
            or r['manifest'] != pins[host] for host, r in zip(HOSTS, rows)):
        return None
    audits, reports = {}, []
    for host in HOSTS:
        checksum, data = remote(host, READ_AUDIT).split()
        raw = zlib.decompress(base64.b64decode(data, validate=True))
        assert hashlib.sha256(raw).hexdigest() == checksum.decode()
        audits[host] = raw
        report = json.loads(raw)
        assert report['host'] == host and report['manifest'] == pins[host]
        assert len(report['records']) == 260
        reports.append(report)
    return audits, summarize(plan, reports, pins)


def collect(folder):
    if not __debug__:
        raise RuntimeError('Assertions required')
    pins = json.loads((folder/'h155-manifests.json').read_bytes())
    plan = json.loads((folder/'h155-evolution-h106-plan.json').read_bytes())
    log = folder/'progress.jsonl'
    with log.open('x') as out:
        for attempt in range(13 * 24 + 1):
            rows = snapshot(pins)
            print(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                  hosts=rows)), file=out, flush=True)
            if any(r.get('stopped') for r in rows):
                save(folder/'STOPPED', dict(reason='queue failure', hosts=rows))
                return
            try:
                result = receive(plan, pins, rows)
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if result is not None:
                audits, summary = result
                for host, raw in audits.items():
                    with (folder/f'h155-{host}.json').open('xb') as f:
                        f.write(raw)
                save(folder/'h155-summary.json', summary)
                return
            if attempt < 13 * 24:
                time.sleep(3600)
        save(folder/'STOPPED', dict(reason='collection deadline', hosts=rows))


if __name__ == '__main__':
    collect(Path(__file__).resolve().parent)
