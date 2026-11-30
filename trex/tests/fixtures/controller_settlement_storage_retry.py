"""Fixtures and helpers that ``test_controller_settlement_storage_retry.py`` shares with other test modules."""

import json
from pathlib import Path
from types import SimpleNamespace
from trex.execution.resource_watch import marker_path
from trex.execution.worker_accounting import launch_key
from trex.observations import ledger as observation_ledger
from trex.schemas import DispatchRecord, ResultRecord
from trex.tests.fixtures.tranches_ledger_liveness import add_observation, dead_process
from trex.tests.fixtures.tranche_controller import add_final, bridge


EIO = (5, "Input/output error")


def _fail_text_reads(monkeypatch, *paths, error=EIO):
    """Make ``Path.read_text`` raise ``OSError(*error)`` for ``paths`` while switched on."""
    real = Path.read_text
    switch = {"on": True}
    def read_text(self, *args, **kwargs):
        if switch["on"] and self in paths:
            raise OSError(*error)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    return switch


def _marker(adapter, slot, *, ended_at):
    """The resource watcher's completion marker for ``slot`` (launched at 100 s)."""
    path = marker_path(adapter, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"launch_key": launch_key(slot), "candidate_id": slot.cand.candidate_id,
                                "started_at": slot.launched_at, "ended_at": ended_at}))
    return path


def _rows(archive):
    return sorted(r.result_id.split("_")[1] if r.result_id.startswith("worker_") else r.result_id
                  for r in archive.iter_records(ResultRecord))


def _dispatch(archive, slot, dispatch_id="d1"):
    archive.append(DispatchRecord(dispatch_id, slot.tick_id, slot.cand.candidate_id, "started",
                                  worker_started_at=slot.launched_at, output_dir=str(slot.out_dir),
                                  worker_slot="0", gpu_id="1"))


def _claimed_L(bridge, tmp_path):
    adapter, candidate, _ = bridge
    add_final(bridge)
    adapter.observe_generation(candidate, cumulative_gpu_h=.001, final=True)
    action = adapter.evaluation_candidates()[0]
    if not any(c.candidate_id == action.candidate_id for c in adapter.archive.iter_records(type(action))):
        adapter.archive.append(action)
    oid = action.config_delta["tranche_obligation_id"]
    adapter.ledger.claim_evaluation(oid, token="t1")
    adapter.archive._sequence_tranche_controller = adapter
    out = tmp_path / "L"
    out.mkdir()
    return adapter, action, oid, out


def _claimed_observation(bridge, tmp_path):
    adapter, generation, _ = bridge
    adapter.archive._sequence_tranche_controller = adapter
    add_final(bridge)
    adapter.observe_generation(generation, cumulative_gpu_h=.001, final=True)
    add_observation(adapter.ledger, "g", adapter.ledger.read()["batches"]["g"]["final_rows"][0])
    cand = adapter.observation_candidates()[0]
    oid = cand.config_delta["observation_id"]
    adapter.archive.append(cand)
    observation_ledger.claim(adapter.ledger, oid, token="o1")
    observation_ledger.acknowledge(adapter.ledger, oid, token="o1", process=dead_process())
    out = tmp_path / "obs_worker"
    out.mkdir()
    return adapter, cand, oid, out


def _running_canary(bridge, tmp_path):
    import os
    from trex.tests.fixtures.tranches_ledger_liveness import canary_input, degraded_without_L
    adapter, _, pdb = bridge
    degraded_without_L(bridge)
    adapter.qualification_canary_input = canary_input(adapter, pdb)
    assert adapter.service_evaluator_canary()["status"] == "queued"
    [canary] = adapter.canary_candidates()
    out = tmp_path / "canary"
    out.mkdir()
    adapter.guarded_dispatch(canary, lambda: (SimpleNamespace(pid=os.getpid()), out, "", "", "A", "B"))
    return adapter, canary, out
