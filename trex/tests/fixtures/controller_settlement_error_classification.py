"""Fixtures and helpers that ``test_controller_settlement_error_classification.py`` shares with other test modules."""

from pathlib import Path
from trex import controller
from trex.execution.worker_supervision import supervise_worker_slots
from trex.tests.fixtures.controller_settlement_storage_retry import EIO
from trex.tests.fixtures.worker_supervision import _dependencies


ENOENT = (2, "No such file or directory")


def _fail_path(monkeypatch, method, *paths, error=EIO):
    """Make ``Path.<method>`` raise ``OSError(*error)`` for ``paths`` while switched on."""
    real = getattr(Path, method)
    switch = {"on": True}
    def wrapped(self, *args, **kwargs):
        if switch["on"] and self in paths:
            raise OSError(*error)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, method, wrapped)
    return switch


def _malformed(*_args):
    raise RuntimeError("malformed native output")


def _live_dependencies():
    return _dependencies(parse_worker_output=controller._parse_and_archive_worker_output,
                         record_parse_failure=controller._append_parse_failed_dispatch_record)


def _supervise(slot, adapter, now):
    return supervise_worker_slots([slot], archive=adapter.archive, target=adapter.target, auto_chain_sequence=[0],
                                  dependencies=_live_dependencies(), clock=lambda: now)


def _restart(adapter):
    controller._recover_worker_outputs(adapter.archive, adapter.target, [0])
