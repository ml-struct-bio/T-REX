"""Failure boundaries across packages: decision episodes, prompt bins, executable protocols, geometry
precedence, export wiring, scheduler accounting and the initial L quota.

Synthetic fixtures only; no GPU, predictor, native method or LLM call.
"""
import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex import campaign_contract
pass

from trex.decision_context import OBSERVATION_BIN_CHARS, prompt_view
from trex.decision_memory import episodes
from trex.execution import campaign_runtime as runtime
from trex.execution.scheduler_accounting import IDLE_CAUSES, SchedulerMeter, idle_cause, pending_counts
from trex.identity import digest
from trex.tests.fixtures.method_views import l_reservation_quota
from trex.methods.registry import MethodRegistry
from trex.methods.resolve import ReceiptVerifier, initial_l_quota, resolve
from trex.proton.registry import geometry_status
from trex.tests.fixtures import tranche_archive_pool as cx
from trex.tests.fixtures.campaign_control import campaign  # noqa: F401 - pytest fixture
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - pytest fixture
from trex.tests.fixtures.methods_registry_and_resolver import _campaign, _exact, _int, clean_plugins, write_receipt  # noqa: F401
from trex.tests.fixtures.proton_lane_integration import observation_card, with_protocols

SCHEMA = "trex.full-target-geometry-review.v1"


# ------------------------------------------------------------------ decision episodes

def _decision_on(adapter, batch_id):
    def apply(state):
        state.setdefault("scientific_decisions", {})["d_fixed"] = {
            "snapshot_id": "fixture", "approved_candidate_ids": [],
            "actions": [{"action": "stop", "expected_information": "fixture",
                         "subject_ref": {"archive_id": adapter.origin, "kind": "batch", "local_id": batch_id}}]}
    adapter.ledger._mutate("fixture_decision", {}, apply)


def test_episode_on_a_reserve_wave_batch_reads_the_archived_candidate_family(campaign):
    adapter, evidence = campaign
    # reserve_wave records the family; a batch recorded without it must still be read from
    # the archived candidate.
    assert adapter.ledger.read()["batches"]["g"]["method_family"] == "fake_generator"
    adapter.ledger._mutate("pre_fx1_batch", {}, lambda state: state["batches"]["g"].pop("method_family"))
    assert "method_family" not in adapter.ledger.read()["batches"]["g"]  # reserve_wave batch without a recorded family
    _decision_on(adapter, "g")
    state, summary = adapter.ledger.read(), adapter.ledger.summary()
    capsules, sources = episodes(adapter.origin, state, summary, [], target_profile=adapter.target_profile,
                                 evaluator=adapter.evaluator)  # no lookup: unrecorded, never guessed
    assert capsules[0]["families"] == []
    assert sources[0][1]["batches"]["g"]["method_family_source"] == "unrecorded_fixed_wave_batch"
    context = runtime.project(adapter, replace(evidence, task_context={}))
    capsule = next(c for c in context["decision_episode_memory"] if c["decision_id"] == "d_fixed")
    assert capsule["families"] == ["fake_generator"]


# --------------------------------------------------------------------- prompt bins

def test_prompt_rows_keep_bounded_observation_bins(campaign):
    _, evidence = campaign
    context = copy.deepcopy(evidence.task_context)
    row = context["input_rows"][0]
    row["bins"].update(observation_kind="complex_prediction", protocol_id="esmfold2_complex_prediction",
                       pose_support="inconclusive_or_unavailable", pose_label="x" * 500, unrelated_bin="dropped")
    shown = next(r for r in prompt_view(context)["input_rows"] if r["ref"] == row["ref"])
    assert shown["bins"]["observation_kind"] == "complex_prediction" and shown["bins"]["protocol_id"] == ("esmfold2_complex_prediction")
    assert shown["bins"]["pose_support"] == "inconclusive_or_unavailable"
    assert len(shown["bins"]["pose_label"]) == OBSERVATION_BIN_CHARS and "unrelated_bin" not in shown["bins"]


# ---------------------------------------------------------------- executable at build

def test_card_build_requires_an_executable_protocol_not_only_a_qualified_one(campaign, monkeypatch):
    _, evidence = campaign
    evidence = with_protocols(evidence, {"r_q": {"kind": "complex_prediction", "qualified": True, "registered": True,
                                                 "executable": False, "unavailable_reason": "attempt_cap_s_not_configured"}})
    row_ref = evidence.task_context["input_rows"][0]["ref"]
    card = observation_card(evidence, [{"request_id": "r", "kind": "complex_prediction", "protocol_id": "r_q", "input_ref": row_ref}])
    # Even if validation-side gating were bypassed, the family build itself refuses it.
    monkeypatch.setattr(campaign_contract, "unexecutable_observation", lambda hypothesis, context: None)
    built, rejected = campaign_contract.build_with_rejections([card], evidence)
    assert built == [] and len(rejected) == 1
    assert rejected[0].code == "observation_unavailable" and "not executable now" in rejected[0].reason


# ------------------------------------------------- geometry precedence

def _review(root, name, subject, status, *, automated, evidence):
    path = Path(root) / "proton_registry" / "geometry_reviews" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema": SCHEMA, "subject_sha256": subject, "target_profile_sha256": digest(cx.TARGET),
            "status": status, "review": {"reviewer": ("automated:fixture" if automated else "operator:fixture"),
                                         "rationale": f"{status} fixture", "files": {str(evidence): cx.sha(evidence)}}}
    if automated:
        from trex.observations.geometry import definition_sha256
        body.update(automated=True, definition_sha256=definition_sha256(None), rule_profile=None)
    path.write_text(json.dumps(body))
    return path


def test_human_review_supersedes_automated_review_required_never_blocked(tmp_path):
    evidence = tmp_path / "flags.txt"
    evidence.write_text("flags\n")
    a, b, c = digest("a"), digest("b"), digest("c")
    _review(tmp_path, "a_auto.json", a, "review_required", automated=True, evidence=evidence)
    human = _review(tmp_path, "a_human.json", a, "clear", automated=False, evidence=evidence)
    _review(tmp_path, "b_auto.json", b, "blocked", automated=True, evidence=evidence)  # mapping error
    _review(tmp_path, "b_human.json", b, "clear", automated=False, evidence=evidence)
    _review(tmp_path, "c_auto.json", c, "review_required", automated=True, evidence=evidence)
    target = digest(cx.TARGET)
    status = geometry_status(tmp_path, subject_sha256s=[a], target_profile_sha256=target)
    assert status["status"] == "clear" and status["precedence"] == "human_review_supersedes_automated_review_required"
    superseded = [r for r in status["reviews"] if r.get("superseded_by")]
    assert len(superseded) == 1 and superseded[0]["superseded_by"] == [{"path": str(human), "sha256": cx.sha(human)}]
    blocked = geometry_status(tmp_path, subject_sha256s=[b], target_profile_sha256=target)
    assert blocked["status"] == "blocked" and "precedence" not in blocked
    # A human review of another subject never supersedes this subject's automated flag.
    both = geometry_status(tmp_path, subject_sha256s=[a, c], target_profile_sha256=target)
    assert both["status"] == "review_required" and both["reason"] == "conflicting_or_invalid_geometry_reviews"


# ------------------------------------------------------------ export wiring

# ----------------------------------------------------------- scheduler accounting

def test_observation_attempts_are_observation_work_not_pending_generation(tmp_path):
    pending = ["tranche_L_a", "tranche_obs_x_a1", "tranche_obs_y_a1", "g1"]
    assert pending_counts(pending) == {"ready_L": 1, "ready_observation": 2, "pending_generation": 1}
    healthy = {"blocks_planning": False, "evaluator_health": "healthy"}
    assert idle_cause(free=1, barrier=healthy, ready_L=0, ready_observation=1, pending_generation=1,
                      activity=None) == "ready_observation_dispatch_delay"
    assert idle_cause(free=1, barrier=healthy, ready_L=1, ready_observation=1, pending_generation=0,
                      activity=None) == "ready_L_dispatch_delay"
    assert IDLE_CAUSES.index("ready_L_dispatch_delay") < IDLE_CAUSES.index("ready_observation_dispatch_delay")\
        < IDLE_CAUSES.index("reserved_wave_capacity")
    meter = SchedulerMeter(tmp_path)
    slots = [SimpleNamespace(busy=False)]
    meter.observe(slots, barrier=healthy, now=0, **pending_counts(["tranche_obs_x_a1"]))
    meter.observe(slots, barrier=healthy, now=36, **pending_counts([]))
    interval = json.loads(meter.path.read_text())["intervals"][0]
    assert interval["idle_cause"] == "ready_observation_dispatch_delay"
    assert interval["ready_observation"] == 1 and interval["pending_generation"] == 0


# ------------------------------------------------------- initial L quota (one rule)

def test_control_actions_quota_is_the_resolved_method_rule(tmp_path, monkeypatch, clean_plugins):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    clean_plugins("", entrypoints=False)
    registry = MethodRegistry.discover()
    target, evaluator = {"t": 1}, {"e": 1}
    verifier = ReceiptVerifier(digest(target), digest(evaluator), "adaptive_qualification")
    cases = [("proteinmpnn_redesign", _exact("num_seq_per_target", 4),
              [{}, {"num_seq_per_target": 2}, {"num_seq_per_target": 64}]),
             ("proteinmpnn_redesign", _exact("num_seq_per_target", 8), [{}, {"num_seq_per_target": 3}]),
             ("complexa_beam", {"kind": "bounded_initial_tranche", "initial_unique_limit": 4}, [{}, {"nsamples": 1}]),
             ("complexa_beam", {}, [{}])]
    for index, (family, bound, deltas) in enumerate(cases):
        binding = write_receipt(tmp_path, family, target, evaluator, bound=bound, tag=str(index))
        method = resolve(registry, _campaign(capabilities={family: binding}), verifier=verifier).methods[family]
        snapshot_bound = method.snapshot_entry()["output_bound_semantics"]
        for delta in deltas:
            assert initial_l_quota(snapshot_bound, delta) == l_reservation_quota(method, delta)
    assert initial_l_quota(_exact("max_trajectories", 4), {"max_trajectories": 2}) == 2
    with pytest.raises(ValueError):
        initial_l_quota(_exact("max_trajectories", 4), {"max_trajectories": 0})
