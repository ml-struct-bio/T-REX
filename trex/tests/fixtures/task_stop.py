"""Test-only ``record_stop``: writes the campaign stop request that ``stop_requested`` reads."""
from __future__ import annotations

from trex.tasks.contracts import DecisionRequest
from trex.tasks.control import active_control
from trex.tasks.journal import record_event


def record_stop(archive, state_id, rationale):
    control = active_control()
    request = DecisionRequest(state_id, control.bundle.sha256, "stop", "Stop new campaign dispatch", None, None, (),
                              rationale, (), 0, "no new computation", 0, 0, "controller_stop")
    record_event(archive.root, control.bundle.sha256, "request", request)
    return request
