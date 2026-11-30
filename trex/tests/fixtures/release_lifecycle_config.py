"""Fixtures and helpers that ``test_release_lifecycle_config.py`` shares with other test modules."""
from __future__ import annotations

import json
from trex import campaign_entry as ce


class _FakeAdapter:
    """Boundary stand-in for TrancheController in the POST drain (no GPU, no ledger)."""

    def __init__(self, archive, **kwargs):
        archive._sequence_tranche_controller = self
        self.queued = False
        self.ledger = self

    def read(self):
        return {"scientific_stop_requested": True}

    def summary(self):
        return {}

    def barrier(self):
        return {}

    def assert_recovery_settled(self):
        pass

    def recover_auxiliary_attempts(self):
        return {}

    def quarantine_settled_incompletes(self):
        return []

    def qualify_evaluator(self, path):
        pass

    def service_ph_tau(self):
        pass

    def queue_evaluations(self, pending):
        if not self.queued:
            pending.append("L-1")
            self.queued = True


def _drain_fixture(tmp_path, monkeypatch, *, on_supervise=None):
    import time as time_module
    from types import SimpleNamespace
    from trex import controller
    from trex.campaign import runtime
    from trex.execution import tranche_controller
    run = tmp_path / "run"
    (run / "archive").mkdir(parents=True)
    (run / ce.FILES["controller_config"]).write_text(json.dumps(
        {"target_profile": {"residue_mapping": []}, "evaluator_qualification_report": "/x"}))
    (run / ce.FILES["target_constraint"]).write_text(json.dumps({"target_id": "T", "target_class": "protein"}))
    campaign = SimpleNamespace(target=SimpleNamespace(pdb_path=str(tmp_path / "t.pdb")),
                               config=SimpleNamespace(run=SimpleNamespace(seed=0)))
    monkeypatch.setattr(ce, "_check_approval", lambda run_, manifest: {})
    monkeypatch.setattr(ce, "_json", lambda path: {} if path.name == ce.FILES["manifest"] else
                        json.loads(path.read_text()))
    monkeypatch.setattr(ce, "_campaign_env", lambda run_: (campaign, {}))
    monkeypatch.setattr(tranche_controller, "TrancheController", _FakeAdapter)
    monkeypatch.setattr(runtime.RuntimePaths, "from_environment", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(controller, "_recover_worker_outputs", lambda *a, **k: None)
    monkeypatch.setattr(time_module, "sleep", lambda seconds: None)
    calls = {"supervise": 0, "drained": []}

    def supervise(pool, **kwargs):
        calls["supervise"] += 1
        if on_supervise is not None:
            on_supervise(calls["supervise"])

    def dispatch(pool, pending, by_id, **kwargs):
        started = 0
        for slot in pool:
            if pending and not slot.busy:
                pending.pop(0)
                slot.proc, started = SimpleNamespace(poll=lambda: None), started + 1
        return started

    def drain_slots(pool, **kwargs):
        import os
        calls["drained"].append({"busy": [slot.gpu_id for slot in pool if slot.busy], **kwargs,
                                 "allocation": os.environ.get("TREX_ALLOCATION_DEADLINE_EPOCH")})
        for slot in pool:
            slot.free()
    monkeypatch.setattr(controller, "supervise_worker_slots", supervise)
    monkeypatch.setattr(controller, "_dispatch_pending_to_free_slots", dispatch)
    monkeypatch.setattr(controller, "drain_worker_slots", drain_slots)
    return run, calls


def _receipt(run):
    (path,) = (run / "post").glob("drain_*.json")
    return json.loads(path.read_text())
