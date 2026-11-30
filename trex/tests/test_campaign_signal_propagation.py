"""A termination signal must escape broad operational error handlers."""

import os
import signal
import subprocess
import sys


def test_campaign_interrupt_is_not_swallowed_by_operational_handler():
    script = """
import os
import signal
import time
from trex.controller import _CampaignInterrupted

def interrupt(signum, frame):
    raise _CampaignInterrupted('stop')

signal.signal(signal.SIGTERM, interrupt)
try:
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)
    except Exception:
        raise SystemExit(12)
except _CampaignInterrupted:
    raise SystemExit(0)
raise SystemExit(13)
"""
    completed = subprocess.run([sys.executable, "-c", script], timeout=10, check=False)
    assert completed.returncode == 0
