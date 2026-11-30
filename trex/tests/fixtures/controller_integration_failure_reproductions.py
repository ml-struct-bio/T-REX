"""Fixtures and helpers that ``test_controller_integration_failure_reproductions.py`` shares with other test modules."""

from trex.schemas import ResultRecord
from trex.tests.fixtures.worker_supervision import _worker_slot, FakeProcess
from trex.tests.fixtures.event_driven_controller import _record_frozen_runtime


def record(slot, rid="prior", cost=.004):
    return ResultRecord(rid, [slot.cand.candidate_id], "fixture", "fake_generator", 
                        {},   cost, "ok")


def slot_at(tmp_path, family="fake_generator"):
    slot = _worker_slot(family, FakeProcess(return_code=0), launched_at=100)
    slot.out_dir = tmp_path
    _record_frozen_runtime(slot.out_dir,slot.cand)
    slot.tick_id = "fixture"
    return slot
