"""Identity errors, label/value conflicts, operator-owned campaign stop and LLM outages."""
from __future__ import annotations
from trex.decision_rule_profiles import a5x_decision_rules
from unittest.mock import patch

import pytest



# ----------------------------------------------------------------------------- failure_reason

def test_evaluation_identity_error_is_shown_like_a_failure_reason():
    """TrancheController.annotate_result writes evaluation_identity_error (not
    failure_reason) when a canonical L fails identity/verification. It is the only
    reason such a row carries, so the LLM sees it, bounded like failure_reason."""
    from trex.decision_context import KEEP_BINS, STATUS_BIN_CHARS, MODERN_KEEP_BINS, compact_row
    assert "evaluation_identity_error" in KEEP_BINS and "evaluation_identity_error" in MODERN_KEEP_BINS
    bins = {"evaluation_status": "incomplete", "canonical_evaluation_class": "unavailable", "ph_admission_status": "incomplete",
            "canonical_primary": "false", "evaluation_identity_error": "AF2 receipt belongs to a different input",
            "af2_confidence_file": "/abs/path/never/shown.npz"}
    row = {"ref": {"kind": "result"}, "bins": bins, "metrics": {}}
    shown = compact_row(row, "test")["bins"]
    assert shown["evaluation_identity_error"] == "AF2 receipt belongs to a different input"
    assert "af2_confidence_file" not in shown
    long = compact_row({**row, "bins": {**bins, "evaluation_identity_error": "x" * 1000}}, "test")["bins"]
    assert long["evaluation_identity_error"].startswith("x" * STATUS_BIN_CHARS)
    assert len(long["evaluation_identity_error"]) < 1000


# ----------------------------------------------------------------------------- label/value conflict

@patch.dict("os.environ", {'TREX_CAMPAIGN_GOAL_PROFILE': 'structural_campaign',
                           'TREX_CANONICAL_OBSERVATION_PROFILE': 'canonical_af2_binder_aligned'})
def test_label_value_conflict_holds_the_row_not_the_tick():
    """A conflicting row is typed and visible in its own prompt form and is excluded
    from every canonical-evidence stream; the other rows are still selected."""
    from trex.decision_context import compact_progress
    from trex.evidence_selection import select_examples
    from trex.identity import digest
    from trex.structural_progress import progress

    def row(name, p, i, r, label):
        return {"ref": {"archive_id": "a", "kind": "result", "local_id": name, "row_sha256": name},
                "metrics": {"pLDDT": p, "iPAE": i, "binder_scRMSD": r}, "family": "f",
                "bins": {"observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete",
                         "canonical_primary": "true", "canonical_evaluation_class": label}}
    good = row("good", 95., .1, 1.0, "strict")
    bad = row("bad", 80., .5, 3.0, "strict")          # labelled strict, raw values are not
    for r in (good, bad):
        r["structural_progress"] = progress(r)
    assert good["structural_progress"]["status"] == "strict"
    assert compact_progress(bad["structural_progress"]) == {"status": "label_value_conflict"}
    chosen, reasons, _ = select_examples([good, bad], dependencies=set(), admitted=set(), limit=4)
    by_name = {r["ref"]["local_id"]: reasons[digest(r["ref"])] for r in chosen}
    assert by_name["good"] == "canonical_strict_root_example"
    assert by_name.get("bad") != "canonical_strict_root_example"


# ----------------------------------------------------------------------------- campaign stop

from trex.tests.fixtures.campaign_control import action, campaign  # noqa: E402,F401 - fixtures
from trex.tests.fixtures.tranche_controller import bridge  # noqa: E402,F401
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: E402,F401


@pytest.mark.parametrize("profile", ["structural_campaign"])
def test_the_llm_cannot_stop_the_modern_campaign_but_target_frame_keeps_it(campaign, monkeypatch, profile):
    """Ending a structural campaign is the operator's: the structural schema/subjects offer no campaign stop and an
    attempted one is a typed rejection; the launch-level stop remains."""
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import ACTION_SCHEMA, ActionRejected, action_schema, apply_actions
    adapter, evidence = campaign                                   # target-frame profile
    context = runtime.project(adapter, replace(evidence, task_context={}))
    assert context["action_schema"]["allowed_subject_kinds"]["stop"] == ["batch", "campaign"]
    assert "campaign" in context["subjects"]
    stop = action(replace(evidence, task_context=context), None, verb="stop", kind="campaign",
                  local=adapter.target.target_id)

    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    schema = action_schema()
    # Under these rules stop may also name a pending standby launch (candidate).
    assert schema["allowed_subject_kinds"]["stop"] == ["batch", "candidate"]
    assert "campaign" not in schema["subject_ref"]["kind"]
    # The structural schema also carries the ``A5X_SCHEMA_TEXT`` rule sentences (extend expiry, per-action rejections).
    from trex.execution.control_actions import A5X_SCHEMA_TEXT
    changed = {"allowed_subject_kinds", "subject_ref", *A5X_SCHEMA_TEXT}
    assert {k: schema[k] for k in A5X_SCHEMA_TEXT} == A5X_SCHEMA_TEXT
    assert {k: v for k, v in schema.items() if k not in changed} == {
        k: v for k, v in ACTION_SCHEMA.items() if k not in changed}
    before = adapter.ledger.read()
    with pytest.raises(ActionRejected) as rejected:
        apply_actions(adapter, context, [stop], [], decision_id="structural_stop")
    assert rejected.value.code == "campaign_stop_reserved_for_operator"
    assert rejected.value.view()["details"]["action"] == "stop"
    assert adapter.ledger.read() == before and not before.get("scientific_stop_requested")

    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    assert action_schema() is ACTION_SCHEMA
    apply_actions(adapter, context, [stop], [], decision_id="frame_stop")
    assert adapter.ledger.read()["scientific_stop_requested"]


@pytest.mark.parametrize("profile", ["structural_campaign"])
def test_modern_projection_offers_no_campaign_subject(campaign, monkeypatch, profile, target_campaign):
    from dataclasses import replace
    from trex.decision_context import core_view, prompt_view
    from trex.execution import campaign_runtime as runtime
    adapter, evidence = campaign
    if profile == "structural_campaign":
        target_campaign(adapter.target.target_id)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", profile)
    context = runtime.project(adapter, replace(evidence, task_context={}))
    assert "campaign" not in context["subjects"]
    # Under these rules stop may also name a pending standby launch (candidate).
    assert context["action_schema"]["allowed_subject_kinds"]["stop"] == ["batch", "candidate"]
    core = core_view(prompt_view(context), supervisor=True)
    assert "campaign" not in core["subjects"] and "campaign|" not in core["subjects"]["form"]


# ----------------------------------------------------------------------------- LLM outage

def test_common_profile_preserves_launch_and_route_control(campaign, monkeypatch, target_campaign):
    from dataclasses import replace
    from trex.execution import campaign_runtime as runtime
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import built, launch

    adapter, evidence = campaign
    _, candidate = built(evidence)
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)],
                  [candidate], decision_id="start", selected_launches=[launch(candidate)])
    target_campaign(adapter.target.target_id)
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    # The launch-level stop remains available.
    for verb, kind, local in (("stop", "batch", candidate.candidate_id),):
        context = runtime.project(adapter, replace(evidence, task_context={}))
        current = replace(evidence, task_context=context)
        proposal = action(current, None, verb=verb, kind=kind, local=local)
        apply_actions(adapter, context, [proposal], [], decision_id=verb)
        state = adapter.ledger.read()
        assert not state.get("scientific_stop_requested")
        assert state["batches"][local]["stop_requested"]

class _Guard:
    def __init__(self, exc=None):
        self.exc = exc

    def check(self, archive):
        if self.exc is not None:
            raise self.exc


def test_internal_snapshot_error_stops_planning_but_ordinary_rejections_do_not(tmp_path):
    import json
    from types import SimpleNamespace
    from trex.controller import _context_integrity_stop
    from trex.identity import ContextIntegrityError, EvidenceSnapshot, RecordRef, digest
    archive = SimpleNamespace(root=tmp_path)
    adaptive = SimpleNamespace(adaptive=True)
    row = {"value": 1}
    ref = RecordRef("00000000-0000-0000-0000-000000000001", "receipt", "history", digest(row))
    row["display"] = "mutation"
    with pytest.raises(ContextIntegrityError) as caught:
        EvidenceSnapshot([(ref, row)])
    assert _context_integrity_stop(caught.value, archive, adaptive).startswith("context_integrity:")
    assert json.loads((tmp_path / "context_integrity_stop.json").read_text())["status"] == "stopped"
    assert _context_integrity_stop(ValueError("bad model reference"), archive, adaptive) is None
    for tranches in (None, SimpleNamespace(adaptive=False)):
        with pytest.raises(ContextIntegrityError):
            _context_integrity_stop(caught.value, archive, tranches)


def test_llm_outage_stops_planning_only_in_a_tranche_campaign():
    from types import SimpleNamespace
    from trex.controller import _llm_outage_stop
    from trex.llm.auth_health import AuthenticationHealthStop
    from trex.llm.context_health import ContextHealthStop
    adaptive = SimpleNamespace(adaptive=True)
    assert _llm_outage_stop((_Guard(), _Guard()), None, adaptive) is None
    for exc in (AuthenticationHealthStop("auth x3"), ContextHealthStop("context x3")):
        assert _llm_outage_stop((_Guard(exc),), None, adaptive) == str(exc)
        with pytest.raises(type(exc)):                     # no tranche ledger: unchanged behaviour
            _llm_outage_stop((_Guard(exc),), None, None)
        with pytest.raises(type(exc)):                     # fixed qualification makes no LLM plan
            _llm_outage_stop((_Guard(exc),), None, SimpleNamespace(adaptive=False))
    with pytest.raises(RuntimeError, match="other"):       # only the two health stops are outages
        _llm_outage_stop((_Guard(RuntimeError("other")),), None, adaptive)


def test_llm_outage_drain_waits_for_admitted_L_and_running_leases(tmp_path):
    import time
    from types import SimpleNamespace
    from trex.execution.tranche_controller import TrancheController
    from trex.tests.fixtures.sequence_tranches import complete, make_ledger, row
    ledger = make_ledger(tmp_path, total=400.)
    ledger.reserve_wave(request_id="w", launches=[{"candidate_id": "g", "native_cap_gpu_h": 1.0,
                                                    "lease_expires_at": time.time() + 3600}])
    ledger.reserve_wave(request_id="w2", launches=[{"candidate_id": "never", "native_cap_gpu_h": 1.0,
                                                     "lease_expires_at": time.time() + 3600}])
    ledger.offer("g", rows=[row(ledger, n) for n in range(2)])
    ledger.charge_generation("g", cumulative_gpu_h=.05, final=True, full_launch_evaluation=a5x_decision_rules())
    controller = SimpleNamespace(ledger=ledger, calibration_outstanding=lambda state=None: [])
    drained = lambda busy: TrancheController.outage_drain_complete(controller, busy=busy)  # noqa: E731
    assert not drained(False), "admitted L still queued"
    for oid in list(ledger.read()["obligations"]):
        complete(ledger, oid)
    assert not drained(True), "a running lease/L still holds the exit"
    # The never-started approved member is not drained (it stays reserved for a resume).
    assert ledger.read()["batches"]["never"]["dispatch_state"] == "reserved"
    assert drained(False)
    controller.calibration_outstanding = lambda state=None: ["repeat"]
    assert not drained(False)


def test_llm_outage_block_sits_after_ready_L_dispatch_and_before_generation_and_planning():
    """A source-order guarantee: the LLM-outage branch runs after the ready-L dispatch and before any
    generation dispatch or planning call."""
    import inspect
    from trex import controller
    loop = inspect.getsource(controller._TrancheLoop._iteration)
    ready_L = loop.index("self._dispatch_ready_L()")
    outage = loop.index("if tranches.outage_drain_complete(")
    assert ready_L < outage < loop.index("self._dispatch_pending()")
    assert outage < loop.index("self._decide(")
    source = inspect.getsource(controller._TrancheLoop)
    assert "auth_health.check(archive)" not in source and "context_health.check(archive)" not in source
