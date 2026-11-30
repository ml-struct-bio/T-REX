"""Exact worker-launch keys shared by configuration, receipt and cost readers."""
from __future__ import annotations

import hashlib
import json


def launch_key(slot) -> str:
    identity = [slot.tick_id, slot.cand.candidate_id, str(slot.out_dir),
                slot.slot_id, slot.launched_at]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
