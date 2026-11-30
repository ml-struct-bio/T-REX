"""A TERM-responsive child can flush after its session leader exits."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from trex.backends import process_management as pm


def test_group_grace_allows_child_flush_after_leader_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'SIGTERM_GRACE_S', .6)
    ready, flushed = tmp_path / 'ready', tmp_path / 'flushed'
    child = ('import signal,sys,time; from pathlib import Path\n'
             'def stop(*args):\n'
             ' time.sleep(.15)\n'
             ' Path(sys.argv[2]).write_text("flushed")\n'
             ' raise SystemExit(0)\n'
             'signal.signal(signal.SIGTERM,stop)\n'
             'Path(sys.argv[1]).write_text("ready")\n'
             'time.sleep(60)\n')
    leader_code = ('import subprocess,sys,time; '
                   'subprocess.Popen([sys.executable,"-c",sys.argv[1],sys.argv[2],sys.argv[3]]); '
                   'time.sleep(60)')
    proc = subprocess.Popen([sys.executable, '-c', leader_code, child, str(ready), str(flushed)],
                            start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        pm.terminate_process_group(proc)
        assert flushed.read_text() == 'flushed'
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
