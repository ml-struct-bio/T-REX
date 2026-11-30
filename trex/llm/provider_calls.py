"""Provider processes of the role calls in flight in this controller.

A CLI provider runs in its own session, so the controller's stop signal does not reach
it: after an operator stop the decision thread would stay inside the call and the cutoff
would record an unresolved decision. After that stop no decision can authorize work, so
``stop_all`` ends the registered calls before the cutoff waits for the decision thread.
A stopped call fails with unknown cost and authorizes nothing. A call that registers
after the planning deadline is stopped at once, so none starts behind the stop.
"""
from __future__ import annotations

import contextlib
import os
import signal
import threading
import time

_LOCK = threading.Lock()
_RUNNING: dict[int, dict] = {}


def _planning_closed() -> bool:
    deadline = os.environ.get("TREX_PLANNING_DEADLINE_EPOCH")
    return bool(deadline) and float(deadline) <= time.time()


def _stop(pgid: int, call: dict) -> None:
    call["stopped"] = True
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@contextlib.contextmanager
def registered(pgid: int):
    """Track the provider session ``pgid`` (its leader's pid) for one call.

    Yields ``{"stopped": bool}``; ``stopped`` becomes True when the call was ended here."""
    call = {"stopped": False}
    with _LOCK:
        _RUNNING[pgid] = call
        if _planning_closed():
            _stop(pgid, call)
    try:
        yield call
    finally:
        with _LOCK:
            _RUNNING.pop(pgid, None)


def stop_all() -> int:
    """End every registered provider call; the number stopped."""
    with _LOCK:
        for pgid, call in _RUNNING.items():
            _stop(pgid, call)
        return len(_RUNNING)
