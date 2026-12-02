"""Fixtures and helpers that ``test_tranche_loop_async.py`` shares with other test modules."""

import threading
import time
from types import SimpleNamespace
import pytest
from trex import controller
from trex.archive import Archive
from trex.campaign.runtime import ControllerLoopConfig
from trex.campaign.runtime.worker import WorkerSlot
from trex.execution.progress_checkpoint import ProgressCheckpointResult
from trex.schemas import LaunchDecision


VALID = {"planner": {"valid": True, "n_cards": 1}, "supervisor": {"valid": True},
         "candidates": {"n_total": 1}, "evidence": {"state_label": "low_evidence"}}


class _Ledger:
    def native_cpu_resources(self):
        return {}

    def read(self):
        return {"batches": {}, "scientific_stop_requested": False}

    _read_view = read

    def lease(self, batch_id):
        raise ValueError(f"No lease for batch {batch_id}")  # as TrancheLedger.lease for a batch it does not hold

    def barrier(self):
        return {"blocks_planning": False, "evaluator_health": "healthy"}


class _Tranches:
    def __init__(self, mode):
        self.ledger, self.adaptive = _Ledger(), True
        self.config = {"mode": "adaptive", "planning_mode": mode}
        self.maintain_error = None
        self.backfills, self.backfill_running, self.backfill_admits, self.admitted = [], set(), [], []

    def maintain(self):
        if self.maintain_error is not None:
            raise self.maintain_error

    def queue_evaluations(self, pending):
        pending[:0] = [f"tranche_L_{oid}_a1" for x in self.admitted for oid in x["obligation_ids"]
                       if f"tranche_L_{oid}_a1" not in pending]

    def canonical_priority_ids(self, pending, candidates):
        return [cid for cid in pending if cid.startswith("tranche_L_")]

    def idle_backfill(self, free):
        self.backfills.append(free)
        self.admitted.extend(self.backfill_admits)
        return self.backfill_admits

    def idle_backfill_running(self):
        return self.backfill_running

    def calibration_outstanding(self, state):
        return []

    def outage_drain_complete(self, busy):
        return True

    def wait_state(self, **kwargs):
        return None

    def record_wait_state(self, wait):
        return False


class _Budget:
    def __init__(self, root):
        pass

    def exhausted(self):
        return False


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime, provider_budget
    calls = {"reaped": 0, "dispatched": [], "decision_threads": [], "reviews": []}
    release = threading.Event()
    monkeypatch.setattr(controller, "supervise_worker_slots",
                        lambda *a, **kw: calls.__setitem__("reaped", calls["reaped"] + 1))
    monkeypatch.setattr(controller, "refresh_progress_checkpoint", lambda *a, **kw: ProgressCheckpointResult(
        last_checkpoint_at=0., latest_state=None, wrote_checkpoint=False))
    monkeypatch.setattr(controller, "_tranche_planning_signature", lambda *a, **kw: ("same",))
    monkeypatch.setattr(controller, "_llm_outage_stop", lambda *a, **kw: None)
    monkeypatch.setattr(controller, "dispatch_open", lambda: True)
    monkeypatch.setattr(controller, "_dispatch_pending_to_free_slots",
                        lambda pool, queue, *a, **kw: calls["dispatched"].append(list(queue)) or 0)
    monkeypatch.setattr(campaign_runtime, "queue_approved_generation",
                        lambda adapter, pending: calls.__setitem__("replays", calls.get("replays", 0) + 1))
    monkeypatch.setattr(campaign_runtime, "review_schedule",
                        lambda adapter, pool: {"due": [], "unchanged": [], "signatures": {}})
    monkeypatch.setattr(provider_budget, "ProviderBudget", _Budget)
    archive = Archive(tmp_path)

    def tick(archive_, target, *, tick_id, **kwargs):
        calls["decision_threads"].append(threading.current_thread().name)
        calls.setdefault("slots", []).append(kwargs.get("available_slots_override"))
        assert release.wait(10), "test never released the decision"
        outcome = calls.get("outcome", "launch")
        if outcome == "raise":
            raise RuntimeError("fixture: provider transport failed")
        if outcome == "launch":
            archive_.append(LaunchDecision(launch_id=f"L:{tick_id}", tick_id=tick_id, candidate_id=f"cand:{tick_id}",
                                           status='selected', mode=None, system_reason="fixture"))
        return calls.get("summary", VALID)

    monkeypatch.setattr(controller, "run_live_tick", tick)

    def make(mode="async", iterations=None):
        tranches = _Tranches(mode)
        return controller._TrancheLoop(
            args=SimpleNamespace(max_wall_h=1.0, target_pdb="t.pdb", archive_root=str(tmp_path)),
            archive=archive, target=SimpleNamespace(target_id="T"), tranches=tranches,
            pool=[WorkerSlot(slot_id=0, gpu_id="0"), WorkerSlot(slot_id=1, gpu_id="1")], pending=[],
            cfg=None, round_id=0, elapsed_offset_h=0., started_monotonic=time.monotonic(),
            planning_deadline=time.time() + 3600, supervision_deadline=None, worker_supervision=None,
            adaptive_timeouts=None, dispatch_candidate=None, chain_seq_ref=[0], dispatch_retries={},
            dispatch_defer_seen=set(), observe_scheduler=lambda activity=None: None, guards=(),
            loop_config=ControllerLoopConfig(maximum_iterations=iterations, poll_interval_seconds=0.),
            latest_state=None, worker_gpu_count=2,
            checkpoint_dependencies=controller._progress_checkpoint_dependencies())

    return SimpleNamespace(make=make, calls=calls, release=release, archive=archive, root=tmp_path)


def _finish(loop):
    thread = loop.runner._thread
    if thread is not None:  # an async decision may already have been collected
        thread.join(10)
        assert not thread.is_alive()


class _Running:
    pid = 0

    def poll(self):
        return None


def _occupy(slot, candidate_id, **delta):
    slot.proc, slot.launched_at = _Running(), time.time()
    slot.cand = SimpleNamespace(candidate_id=candidate_id, method_family="structure_refilter", config_delta=delta)


class _Finished:
    pid, returncode = 0, 0

    def poll(self):
        return 0
