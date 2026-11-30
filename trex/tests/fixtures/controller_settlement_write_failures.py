"""Fixtures and helpers that ``test_controller_settlement_write_failures.py`` shares with other test modules."""

from trex import controller
from trex.campaign.runtime import WorkerSlot
from trex.schemas import ResultRecord
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime
from trex.tests.fixtures.worker_supervision import FakeProcess


DISK_FULL = (28, "No space left on device")


def _switch(monkeypatch, owner, name, fails):
    """Make ``owner.name`` raise ENOSPC while switched on and ``fails(*args)`` holds."""
    real = getattr(owner, name)
    switch = {"on": True}
    def wrapped(*args, **kwargs):
        if switch["on"] and fails(*args):
            raise OSError(*DISK_FULL)
        return real(*args, **kwargs)
    monkeypatch.setattr(owner, name, wrapped)
    return switch


def _native(candidate, rid, pdb, ordinal):
    return ResultRecord(rid, [candidate.candidate_id], "target_frame_test", "fake_generator",  {},
                        .001, "ok", {"native_outcome": "accepted", "final_emission_ordinal": str(ordinal)},
                        {"pdb_path": str(pdb)})


def _finished(candidate, out_dir):
    out_dir.mkdir(exist_ok=True)
    _record_frozen_runtime(out_dir,candidate)
    return WorkerSlot(0, "1", proc=FakeProcess(return_code=0), cand=candidate, out_dir=out_dir, launched_at=100.0)


def _parse(slot, adapter, elapsed):
    return controller._parse_and_archive_worker_output(slot, return_code=0, archive=adapter.archive,
        target=adapter.target, auto_chain_sequence=[0], elapsed_gpu_hours=elapsed)
