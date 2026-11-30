"""Failure boundaries of observation_requests: admission, keys, barrier, dispatch, ingest, export.

CPU-only fixtures (synthetic archives/structures). No predictor, GPU or provider is
invoked; worker outputs are replaced by explicit fixtures where noted.
"""
from trex.tests.fixtures.goal_patch import patch_configured
import copy
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trex import campaign_contract
pass

from trex.af2_observation import file_sha256
from trex.decision_context import prompt_view
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import ActionRejected, apply_actions
from trex.identity import RecordRef, digest
from trex.observations import geometry, ingest, linkage, protocols
from trex.observations import ledger as observation_ledger
from trex.observations.identity import af2_evaluation_key, request_identity, request_key
from trex.schemas import ActionCandidate, HypothesisCard, ResultRecord
from trex.tests.fixtures.campaign_control import action, built, campaign, launch  # noqa: F401
from trex.tests.fixtures.tranche_controller import add_final, bridge, write_pdb  # noqa: F401

from trex.tests.fixtures.observations_request_lifecycle import (  # noqa: F401
    LINK_ID,
    MOUSE_ID,
    R_ID,
    RUNTIME,
    qualify,
    obs,
    reproject,
    ref_of,
    item,
    request,
    admit,
    admitted,
)


def r_pose_profile():
    return protocols.r_pose_profile("r_pose_heuristic_cr050_dockq023_v1")


# ------------------------------------------------------------- qualification / advertising

def test_unavailable_protocols_are_shown_with_reasons_and_rejected(obs, tmp_path, monkeypatch):
    from trex import campaign_objective
    patch_configured(monkeypatch, lambda *a: {"secondary_goals": [{
        "id": "comparison", "description": "Compare the declared ortholog and energy conditions."}]})
    adapter, evidence = obs
    configured = adapter.config["campaign"]["observation_protocols"]
    configured[MOUSE_ID] = {"kind": 'mouse_refold'}
    configured["mouse_v9"] = {"kind": 'mouse_refold', "qualified": True}
    configured[LINK_ID] = qualify(adapter, tmp_path, LINK_ID, status="unqualified")
    evidence = reproject(adapter, evidence)
    view = evidence.task_context["observation_protocols"]
    assert view[MOUSE_ID]["qualified"] is False and "no qualification receipt" in view[MOUSE_ID]["unavailable_reason"]
    assert view["mouse_v9"]["registered"] is False and view[LINK_ID]["unavailable_reason"] == "qualification_status=unqualified"
    assert view[R_ID]["qualified"] and view[R_ID]["executable"]
    shown = prompt_view(copy.deepcopy(evidence.task_context))
    table = shown["observation_protocols"]
    assert set(table) == {(pid) for pid in view}
    assert {pid for pid, row in table.items() if row["executable"]} == {
        (pid) for pid in ("canonical_af2_target_aligned", R_ID)}
    assert table[(R_ID)]["input_forms"] == ["input_ref"]
    reasons = {pid: row["unavailable_reason"].split(": ", 1)[0]
               for pid, row in table.items() if not row["executable"]}
    assert reasons == {(MOUSE_ID): "unqualified_protocol",
                       "mouse_v9": "unregistered_protocol",
                       (LINK_ID): "unqualified_protocol"}
    for pid in (MOUSE_ID, "mouse_v9", LINK_ID):
        assert view[pid]["unavailable_reason"] in table[(pid)]["unavailable_reason"]
    assert "unavailable_observation_protocols" not in shown
    assert "observation_request_item" in evidence.task_context["action_schema"]
    revision = adapter.ledger.read()["revision"]
    for pid, kind, code in ((MOUSE_ID, 'mouse_refold', "observation_unavailable"), ("absent_v1", 'mouse_refold', "observation_protocol_unknown"),
                            ("mouse_v9", 'mouse_refold', "observation_unavailable")):
        with pytest.raises(ActionRejected) as error:
            admit(adapter, evidence, [item(ref_of(evidence), pid=pid, kind=kind)], f"bad:{pid}", f"d:{pid}")
        assert error.value.code == code
    assert adapter.ledger.read()["revision"] == revision  # nothing committed


def test_qualification_drift_and_wrong_profile_make_protocol_unavailable(obs, tmp_path):
    adapter, evidence = obs
    config = adapter.config["campaign"]["observation_protocols"][R_ID]
    Path(config["qualification_receipt"]).write_text("{}")
    entry = protocols.entry(adapter, R_ID, config)
    assert entry["qualified"] is False and "changed" in entry["unavailable_reason"]
    (tmp_path / "x").mkdir()
    stale = qualify(adapter, tmp_path / "x", R_ID)
    receipt = json.loads(Path(stale["qualification_receipt"]).read_text())
    receipt["protocol_spec_sha256"] = digest("other spec")
    Path(stale["qualification_receipt"]).write_text(json.dumps(receipt))
    stale["qualification_sha256"] = file_sha256(Path(stale["qualification_receipt"]))
    assert "protocol_spec_sha256 mismatch" in protocols.entry(adapter, R_ID, {**stale, "attempt_cap_s": 1})["unavailable_reason"]
    mouse = protocols.entry(adapter, MOUSE_ID, qualify(adapter, tmp_path / "x", MOUSE_ID))
    assert mouse["qualified"] and not mouse["executable"]
    assert "campaign_observation_profile_is_not_canonical_af2_binder_aligned" in mouse["unavailable_reason"]
    assert "target_package" in mouse["unavailable_reason"]
    no_cap = protocols.entry(adapter, R_ID, {**qualify(adapter, tmp_path / "x", R_ID, status="qualification_only")})
    assert no_cap["unavailable_reason"] == "qualification_status=qualification_only"


# ------------------------------------------------------------- admission, keys, barrier

def test_r_admission_reserves_without_barrier_and_exact_key_reuses(obs):
    adapter, evidence = obs
    before = adapter.ledger.summary()["reserved_gpu_h"]
    response = admit(adapter, evidence, [item(ref_of(evidence))], "r1", "d1")
    entry = response["observation_requests"][0]
    candidate, = adapter.observation_candidates()
    candidate.config_delta["frozen"]["target_chains"].clear()
    fresh, = adapter.observation_candidates()
    assert fresh.config_delta["frozen"]["target_chains"] == ["A"]
    assert entry["created"] and entry["barrier_contract"] == "advisory_non_blocking"
    assert entry["reserved_gpu_h"] == pytest.approx(2 * 600 / 3600)
    assert entry["experimental_endpoints"] == "unmeasured" and entry["strict_or_SU"] is False
    assert adapter.ledger.summary()["reserved_gpu_h"] == pytest.approx(before + entry["reserved_gpu_h"])
    barrier = adapter.ledger.barrier()
    assert not barrier["blocks_planning"] and barrier["blocking_observation_ids"] == []
    record = observation_ledger.records(adapter.ledger.read())[entry["observation_id"]]
    assert record["request_identity"]["seeds"] == [0, 1, 2, 3, 4]
    assert record["request_identity"]["target"]["scope"] == adapter.target_profile["scope"]
    assert record["request_key"] == request_key(record["request_identity"])
    # Same exact input/protocol in a later decision: reuse, no second reservation.
    evidence = reproject(adapter, evidence)
    again = admit(adapter, evidence, [item(ref_of(evidence), rid="o2")], "r2", "d2")["observation_requests"][0]
    assert not again["created"] and again["reused"] and again["observation_id"] == entry["observation_id"]
    assert again["reserved_gpu_h"] == 0 and len(observation_ledger.records(adapter.ledger.read())) == 1
    # Idempotent request replay with identical content returns the earlier response.
    replay = apply_actions(adapter, evidence.task_context, [request(evidence, [item(ref_of(evidence))], "r1")], [],
                           decision_id="d3")
    assert replay.responses["r1"]["observation_requests"][0]["observation_id"] == entry["observation_id"]


def test_resource_ceiling_and_input_validation_are_typed(obs):
    adapter, evidence = obs
    adapter.config["campaign"]["observation_protocols"][R_ID]["attempt_cap_s"] = 3600 * 100
    evidence = reproject(adapter, evidence)
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(ref_of(evidence))], "big", "dbig")
    assert error.value.code == "resource_ceiling"
    assert observation_ledger.records(adapter.ledger.read()) == {}
    adapter.config["campaign"]["observation_protocols"][R_ID]["attempt_cap_s"] = 600
    evidence = reproject(adapter, evidence)
    forged = {**ref_of(evidence), "row_sha256": digest("forged")}
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(forged)], "forged", "dforged")
    assert error.value.code == "observation_input_invalid"
    summary_ref = evidence.task_context["summary_ref"]
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(summary_ref)], "kind", "dkind")
    assert error.value.code == "schema_invalid"
    for bad in ([], [item(ref_of(evidence))] * 2, [{**item(ref_of(evidence)), "input_role": "generated_descendants"}],
                [item(ref_of(evidence), kind="crop")]):
        with pytest.raises(ActionRejected) as error:
            admit(adapter, evidence, bad, f"bad{len(str(bad))}", f"dbad{len(str(bad))}")
        assert error.value.code == "schema_invalid"
    both = request(evidence, [item(ref_of(evidence))], "both")
    both["additional_unique_sequences"] = 2
    with pytest.raises(ActionRejected, match="mutually exclusive"):
        apply_actions(adapter, evidence.task_context, [both], [], decision_id="dboth")


def test_explicit_blocking_contract_only_when_protocol_allows(obs):
    adapter, evidence = obs
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(ref_of(evidence), blocking=True)], "b1", "db1")
    assert error.value.code == "observation_blocking_not_allowed"
    adapter.config["campaign"]["observation_protocols"][R_ID]["blocking_contract_allowed"] = True
    evidence = reproject(adapter, evidence)
    entry = admit(adapter, evidence, [item(ref_of(evidence), blocking=True)], "b2", "db2")["observation_requests"][0]
    assert entry["barrier_contract"] == "explicit_blocking"
    barrier = adapter.ledger.barrier()
    assert barrier["blocks_planning"] and barrier["blocking_observation_ids"] == [entry["observation_id"]]


def test_canonical_L_explicit_admission_reuse_and_alternate_pose(obs, tmp_path):
    adapter, evidence = obs
    other = tmp_path / "alternate.pdb"
    write_pdb(other, shift=.5)  # same sequence, different pose
    candidate = next(c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == "g")
    add_final((adapter, candidate, None), "alt", path=other, ordinal=1)
    adapter.observe_generation(candidate, cumulative_gpu_h=0., final=True)
    evidence = reproject(adapter, evidence)
    canonical = item(ref_of(evidence), pid="canonical_af2_target_aligned", kind="af2_refold")
    entry = admit(adapter, evidence, [canonical], "c1", "dc1")["observation_requests"][0]
    assert entry["mode"] == "canonical_primary_admission" and entry["role"] == "canonical_primary_L"
    state = adapter.ledger.read()
    assert state["obligations"][entry["obligation_id"]]["canonical_primary"] is True
    # An admitted canonical L is outstanding committed L, which is scheduling
    # state. Only an explicit_blocking observation contract joins `blocks_planning`
    # (see test_explicit_blocking_contract_only_when_protocol_allows).
    barrier = adapter.ledger.barrier()
    assert barrier["outstanding_L"] and not barrier["blocks_planning"]
    assert barrier["active_obligation_ids"] == [entry["obligation_id"]]
    oid = entry["obligation_id"]
    adapter.ledger.claim_evaluation(oid, token="t")
    adapter.ledger.finish_evaluation(oid, token="t", cumulative_gpu_h=.001, failure_reason="fixture", failure_class="identity")
    adapter.ledger.quarantine_and_continue(request_id="q", obligation_ids=[oid], evidence_sha256=digest("q"))
    evidence = reproject(adapter, evidence)
    again = admit(adapter, evidence, [{**canonical, "request_id": "c2"}], "c2", "dc2")["observation_requests"][0]
    assert again["mode"] == "existing_canonical_L" and again["reused"]
    alternate = admit(adapter, evidence, [item(ref_of(evidence, "alt"), pid="canonical_af2_target_aligned", kind="af2_refold", rid="c3")],
                      "c3", "dc3")["observation_requests"][0]
    assert alternate["mode"] == "alternate_pose_advisory_canonical_protocol"
    assert alternate["barrier_contract"] == "advisory_non_blocking" and alternate["execution"] == "observation_af2"
    rows = {r["source_ref"]["local_id"]: r for r in adapter.ledger.read()["batches"]["g"]["final_rows"]}
    assert alternate["request_key"] == rows["alt"]["request_key"] != rows["r"]["request_key"]
    assert len(adapter.ledger.read()["obligations"]) == 1  # alternate pose never becomes a primary obligation


def test_advisory_only_requests_may_share_a_wave_canonical_may_not(obs):
    adapter, evidence = obs
    _, candidate = built(evidence)
    wave = action(evidence, candidate)
    tail = request(evidence, [item(ref_of(evidence), pid="canonical_af2_target_aligned", kind="af2_refold")], "mix1")
    with pytest.raises(ActionRejected) as error:
        apply_actions(adapter, evidence.task_context, [wave, tail], [candidate], decision_id="mix1",
                      selected_launches=[launch(candidate)])
    assert error.value.code == "wave_with_tail_extension"
    advisory = request(evidence, [item(ref_of(evidence))], "mix2")
    result = apply_actions(adapter, evidence.task_context, [wave, advisory], [candidate], decision_id="mix2",
                           selected_launches=[launch(candidate)])
    assert list(result) == [candidate.candidate_id] and result.responses["mix2"]["created"] == 1


# ------------------------------------------------------------- dispatch, retry, restart, ingest

def fake_launch(adapter, tmp_path):
    return lambda: (SimpleNamespace(pid=os.getpid()), tmp_path / "worker", "", "r", "A", "B")


def test_dispatch_claims_once_replays_outbox_and_retries_transient_once(obs, tmp_path, monkeypatch):
    from trex.observations import evaluation  # the observation settle path classifies here
    adapter, oid = admitted(obs)
    pending = ["other"]
    ids = adapter.queue_evaluations(pending)
    assert ids == [f"tranche_obs_{oid}_a1"] and pending == ids + ["other"]
    assert adapter.queue_evaluations(list(pending)) == ids  # restart replay: same deterministic outbox
    candidate = adapter.observation_candidates()[0]
    assert candidate.method_family == "observation_esmfold2_r" and candidate.parent_result_id == "r"
    assert adapter.defer_reason([], candidate) is None
    adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "running" and record["attempts"][0]["process"]["pid"] == os.getpid()
    with pytest.raises(ValueError, match="not claimable"):
        adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    # An advisory observation never refuses a restart; it is held for the operator.
    adapter.assert_recovery_settled()
    assert adapter.observation_cap_s(candidate) == pytest.approx(600)
    monkeypatch.setattr(evaluation, "classify_evaluation_failure", lambda slot, exc: "process_exit")
    slot = SimpleNamespace(cand=candidate, out_dir=tmp_path / "worker", proc=None, interruption_reason="")
    spent = adapter.ledger.read()["spent_gpu_h"]
    adapter.settle(slot, cumulative_gpu_h=.01, final=True)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "queued" and record["failure_class"] == "process_exit"  # transient: one retry
    assert adapter.ledger.read()["spent_gpu_h"] == pytest.approx(spent + .01)
    assert adapter.finalized_worker_cost(candidate) == pytest.approx(.01)
    second = adapter.observation_candidates()[0]
    assert second.candidate_id.endswith("_a2")
    with pytest.raises(ValueError, match="different attempt"):
        adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    adapter.guarded_dispatch(second, fake_launch(adapter, tmp_path))
    adapter.settle(SimpleNamespace(**{**vars(slot), "cand": second}), cumulative_gpu_h=.02, final=True)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "incomplete" and record["terminal_basis"] == "transient_retry_exhausted"
    assert record["reserved_gpu_h"] == 0 and adapter.observation_candidates() == []
    assert not adapter.ledger.barrier()["blocks_planning"]  # advisory incomplete never holds the barrier


def test_dispatch_failure_modes_never_duplicate(obs, tmp_path):
    from trex.execution.dispatch import PermanentDispatchSkip
    adapter, oid = admitted(obs)
    candidate = adapter.observation_candidates()[0]
    tampered = replace(candidate, config_delta={**candidate.config_delta, "frozen": {**candidate.config_delta["frozen"],
                                                                                     "sample_seeds": [0]}})
    with pytest.raises(ValueError, match="payload differs"):
        adapter.guarded_dispatch(tampered, fake_launch(adapter, tmp_path))
    def skip():
        raise PermanentDispatchSkip("no parent")
    with pytest.raises(PermanentDispatchSkip):
        adapter.guarded_dispatch(candidate, skip)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "incomplete" and record["failure_class"] == "input_invalid"


def test_dispatch_exception_holds_attempt(obs, tmp_path):
    adapter, oid = admitted(obs)
    candidate = adapter.observation_candidates()[0]
    def crash():
        raise OSError("Popen acknowledgement failed")
    with pytest.raises(OSError):
        adapter.guarded_dispatch(candidate, crash)
    assert observation_ledger.records(adapter.ledger.read())[oid]["status"] == "held"


def native_row(adapter, candidate, oid, *, status="native_complete"):
    return ResultRecord(f"observation_esmfold2_r_{oid[:8]}", [candidate.candidate_id, "r"], adapter.target.target_id,
                        "observation_esmfold2_r",  {"observation_esmfold2_r_completed_samples": 5.,
                                                              "pLDDT": 99.},   .01, "ok",
                        {"evaluation_status": status, "observation_id": oid, "observation_kind": "complex_prediction",
                         "protocol_id": R_ID}, {"output_dir": "unused", "samples": "[]",
                                                "method_launch": "unused"})


def test_ingest_writes_advisory_row_receipt_and_completes(obs, tmp_path, monkeypatch):
    from trex.execution.worker_accounting import append_charged_result
    from trex.success_criteria import is_strict_success
    adapter, oid = admitted(obs)
    candidate = adapter.observation_candidates()[0]
    adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    record = observation_ledger.records(adapter.ledger.read())[oid]
    keys = [digest(["sample", s]) for s in record["frozen_input"]["sample_seeds"]]
    body = {**ingest._base(record, 1), "status": "complete", "evaluation_keys": keys,
            "aggregate": {"raw_label": None, "samples_consistent": False}, "pose_support": "inconclusive_or_unavailable"}
    monkeypatch.setattr(ingest, "_r", lambda adapter, record, attempt, row: (body, {"complete_samples": 5., "planned_samples": 5.}))
    from trex.campaign.runtime import WorkerSlot
    slot = WorkerSlot(0, "0", cand=candidate, out_dir=tmp_path / "worker", launched_at=time.time())
    append_charged_result(adapter.archive, slot, native_row(adapter, candidate, oid), observed_at=time.time())
    stored = next(r for r in adapter.archive.iter_records(ResultRecord) if r.bins.get("observation_id") == oid)
    assert stored.bins["evaluation_status"] == "complete" and stored.bins["pose_support"] == "inconclusive_or_unavailable"
    assert set(stored.metrics) == {"R_complete_samples", "R_planned_samples"} and not is_strict_success(stored.metrics)
    assert stored.bins["canonical_primary"] == "false" and stored.bins["experimental_endpoints"] == "unmeasured"
    adapter.settle(slot, cumulative_gpu_h=.01, final=True)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "complete" and record["evaluation_keys"] == keys
    assert record["receipt"]["result_ref"]["local_id"] == stored.result_id
    receipt = json.loads(Path(record["receipt"]["path"]).read_text())
    assert receipt["experimental_endpoints"]["mouse_pH7.4"] == "unmeasured" and receipt["strict_or_SU"] is False
    adapter.settle(slot, cumulative_gpu_h=.01, final=True)  # replay is idempotent
    with pytest.raises(ValueError, match="replay changed"):
        adapter.settle(slot, cumulative_gpu_h=.02, final=True)
    # The completed observation is citable evidence in the next snapshot.
    context = runtime.project(adapter, replace(obs[1], task_context={}))
    assert context["advisory_observations"]["items"][0]["status"] == "complete"
    assert any(r["local_id"] == "observation:" + oid for r in context["detail_refs"])


def test_ingest_rejects_mismatched_row_without_canonical_metrics(obs, tmp_path):
    from trex.campaign.runtime import WorkerSlot
    from trex.execution.worker_accounting import append_charged_result
    adapter, oid = admitted(obs)
    candidate = adapter.observation_candidates()[0]
    adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    slot = WorkerSlot(0, "0", cand=candidate, out_dir=tmp_path / "worker", launched_at=time.time())
    append_charged_result(adapter.archive, slot, native_row(adapter, candidate, digest("other observation")), observed_at=time.time())
    stored = [r for r in adapter.archive.iter_records(ResultRecord) if candidate.candidate_id in r.parent_ids][-1]
    assert stored.bins["evaluation_status"] == "incomplete" and "pLDDT" not in stored.metrics
    assert stored.bins["observation_native_output"] == "absent"


def test_question_receipts_follow_explicit_observations(obs):
    adapter, evidence = obs
    ref = ref_of(evidence)
    hypothesis = HypothesisCard("h1", 1, "Measure independent pose support", [], requested_observations=[
        {"request_id": "q", "kind": "complex_prediction", "protocol_id": R_ID, "input_ref": ref}])
    adapter.archive.append(hypothesis)
    evidence = reproject(adapter, evidence)
    assert runtime.question_receipts(adapter, hypothesis) == []
    admit(adapter, evidence, [item(ref, hypothesis_id="h1")], "q1", "dq1")
    receipts = runtime.question_receipts(adapter, hypothesis)
    assert [(r["request_id"], r["status"]) for r in receipts] == [("q", "incomplete")]


# ------------------------------------------------------------- identity keys

def test_request_keys_separate_pose_reference_scope_evaluator_and_seed():
    target = {"sequence_sha256": digest("s"), "structure_sha256": digest("t"), "mapping_sha256": digest("m"), "scope": "human"}
    base = dict(kind='mouse_refold', protocol_id=MOUSE_ID, protocol_spec_sha256=digest("spec"), molecule_key=digest("mol"),
                target=target, input_pose={"pose_sha256": digest("p")}, metric_reference={"pose_sha256": digest("r")},
                evaluator={"revision_sha256": digest("e")}, seeds=[0], preparation="x")
    key = request_key(request_identity(**base))
    assert key == request_key(request_identity(**copy.deepcopy(base)))
    variants = [{"input_pose": {"pose_sha256": digest("p2")}}, {"metric_reference": {"pose_sha256": digest("r2")}},
                {"target": {**target, "scope": "mouse"}}, {"evaluator": {"revision_sha256": digest("e2")}},
                {"seeds": [1]}, {"protocol_spec_sha256": digest("spec2")}]
    assert len({request_key(request_identity(**{**base, **v})) for v in variants} | {key}) == len(variants) + 1
    with pytest.raises(ValueError, match="seeds"):
        request_identity(**{**base, "seeds": [-1]})
    audit = {"prepared_features_sha256": digest("f"), "prepared_msa_sha256": digest("m"),
             "prepared_template_sha256": digest("t"), "reference_atom_map_sha256": digest("a")}
    evaluator = {f"{k}_sha256": digest(k) for k in ("revision", "weights", "settings")}
    human = af2_evaluation_key(molecule_key=digest("mol"), target=target, input_pose_sha256=digest("p"), audit=audit,
                               reference_pose_sha256=digest("p"), evaluator=evaluator)
    mouse = af2_evaluation_key(molecule_key=digest("mol"), target={**target, "scope": "mouse",
                               "structure_sha256": digest("mouse")}, input_pose_sha256=digest("p"), audit=audit,
                               reference_pose_sha256=digest("p"), evaluator=evaluator)
    assert human != mouse


# ------------------------------------------------------------- mouse request preparation

# ------------------------------------------------------------- interface linkage

def test_linkage_reads_decomposition_and_checks_sum(tmp_path):
    def receipt(**values):
        path = tmp_path / f"r{len(list(tmp_path.iterdir()))}.json"
        path.write_text(json.dumps({"design_key": "k", "status": "complete", "selective_energy": 3.,
                                    "S_self": 1., "S_binder_neighbors": 1.5, "S_target_neighbors": .5, **values}))
        return path, file_sha256(path)
    path, sha = receipt()
    value = linkage.read_decomposition(path, sha, design_key="k", tolerance=1e-6)
    assert value["S_target_neighbors"] == .5 and value["phenotype"] == "unmeasured"
    for bad, match in (({"selective_energy": 3.1}, "sum"), ({"status": "inadmissible"}, "not complete"),
                       ({"S_self": None}, "nonfinite")):
        path, sha = receipt(**bad)
        with pytest.raises(ValueError, match=match):
            linkage.read_decomposition(path, sha, design_key="k", tolerance=1e-6)
    path, sha = receipt()
    with pytest.raises(ValueError, match="another arm"):
        linkage.read_decomposition(path, sha, design_key="other", tolerance=1e-6)
    with pytest.raises(ValueError, match="changed"):
        linkage.read_decomposition(path, digest("x"), design_key="k", tolerance=1e-6)


# ------------------------------------------------------------- geometry receipts and Proton geometry status

def test_geometry_publication_rule_and_status(tmp_path):
    from trex.proton.registry import geometry_status
    adapter = SimpleNamespace(archive=SimpleNamespace(root=tmp_path))
    evidence = tmp_path / "flags.json"
    evidence.write_text("{}")
    def body(status):
        return {"schema": geometry.SCHEMA, "subject_sha256": digest("subject"), "target_profile_sha256": digest("t"),
                "evaluator_profile_sha256": digest("e"), "evaluation_key": digest(status), "status": status,
                "definition_sha256": geometry.definition_sha256(None), "rule_profile": None,
                "review": {"reviewer": "automated:fixture", "rationale": status, "files": {str(evidence): file_sha256(evidence)}}}
    status = geometry_status(tmp_path, subject_sha256s=[digest("subject")], target_profile_sha256=digest("t"))
    assert status["status"] == "review_required" and status["reason"] == "no_bound_geometry_review"
    # Automated review_required receipts are published too; the Proton registry's
    # precedence lets a later human review supersede them, never a blocked one.
    flagged = geometry.write(adapter, body("review_required"), tmp_path / "observations/geometry_reviews/a.json")
    assert flagged["published"]
    status = geometry_status(tmp_path, subject_sha256s=[digest("subject")], target_profile_sha256=digest("t"))
    assert status["status"] == "review_required" and status["reason"] == "bound_review_requires_review"
    assert status["reviews"][0]["automated"] is True
    human = tmp_path / "proton_registry/geometry_reviews/human.json"
    human.write_text(json.dumps({**body("clear"), "review": {"reviewer": "operator:fixture", "rationale": "groove clear",
                                                             "files": {str(evidence): file_sha256(evidence)}}}))
    status = geometry_status(tmp_path, subject_sha256s=[digest("subject")], target_profile_sha256=digest("t"))
    assert status["status"] == "clear" and status["precedence"] == "human_review_supersedes_automated_review_required"
    assert [r["superseded_by"][0]["path"] for r in status["reviews"] if r.get("superseded_by")] == [str(human)]
    blocked = geometry.write(adapter, body("blocked"), tmp_path / "observations/geometry_reviews/b.json")
    assert blocked["published"]
    status = geometry_status(tmp_path, subject_sha256s=[digest("subject")], target_profile_sha256=digest("t"))
    assert status["status"] == "blocked"
    with pytest.raises(ValueError, match="Immutable"):
        geometry.write(adapter, {**body("blocked"), "status_basis": "changed"}, tmp_path / "observations/geometry_reviews/b.json")


def test_geometry_reviews_disabled_outside_modern(obs):
    adapter, _ = obs
    assert geometry.ensure_reviews(adapter, adapter.ledger.read())["status"] == "disabled"


# ------------------------------------------------------------- export input schemas

# ------------------------------------------------------------- adapters and R plugin

def test_observation_backends_satisfy_extension_contract():
    from trex.backend_extensions import validate_backend_adapter
    from trex.observations.backends import af2_observation, esmfold2_r_observation
    for adapter in (af2_observation(), esmfold2_r_observation()):
        validate_backend_adapter(adapter)
        assert adapter.capability.role == "refilter" and adapter.capability.outputs_diagnostic_only


def test_r_plugin_multichain_token_contract():
    from trex.methods.catalog import import_plugin
    native = import_plugin("trex_esmfold2_r.native")
    adapter = import_plugin("trex_esmfold2_r.adapter")
    definition = adapter.definition()
    assert definition.family == "esmfold2_r_multichain" and definition.refilter
    assert definition.spec["target_support"]["max_chains"] == 3
    launch = {"target": {"chains": [{"chain": c, "sequence": "AAG"} for c in "ABC"], "sequence": "AAG|AAG|AAG"},
              "parent": {"binder_sequence": "WY"},
              "protocol": {"observation": {"sequence_input": {"chains": [["A", "AAG"], ["B", "AAG"], ["C", "AAG"], ["D", "WY"]]}}}}
    labels, seqs = native.chain_plan(launch)
    assert labels == ["A", "B", "C", "D"]
    lookup = {0: "A", 1: "B", 2: "C", 3: "D"}
    names = ["ALA", "ALA", "GLY"] * 3 + ["TRP", "TYR"]
    good = SimpleNamespace(sequence=names, chain_id=[0] * 3 + [1] * 3 + [2] * 3 + [3] * 2,
                           metadata=SimpleNamespace(chain_lookup=lookup))
    native.verify_chain_tokens(good, labels, seqs)
    collapsed = SimpleNamespace(sequence=["ALA", "ALA", "GLY", "TRP", "TYR"], chain_id=[0] * 3 + [3] * 2,
                                metadata=SimpleNamespace(chain_lookup=lookup))
    with pytest.raises(ValueError, match="collapsed"):
        native.verify_chain_tokens(collapsed, labels, seqs)
    merged = SimpleNamespace(sequence=names, chain_id=[0] * 9 + [3] * 2, metadata=SimpleNamespace(chain_lookup=lookup))
    with pytest.raises(ValueError, match="collapsed"):
        native.verify_chain_tokens(merged, labels, seqs)
    launch["protocol"]["observation"]["sequence_input"]["chains"][3] = ["D", "WW"]
    with pytest.raises(ValueError, match="frozen observation"):
        native.chain_plan(launch)


def test_experimental_fields_always_unmeasured():
    from trex import observations
    assert set(observations.EXPERIMENTAL_UNMEASURED.values()) == {"unmeasured"}
    bundle = protocols.bundle()
    assert set(bundle["protocols"][MOUSE_ID]["experimental"].values()) == {"unmeasured"}
    assert all(p["strict_or_SU"] is False for p in bundle["protocols"].values())
    assert campaign_contract.OBSERVATION_EXECUTION_PATHS["mouse_refold"] == ("input_ref",)


# ------------------------------------------------------------- operator receipts

def load_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "qualify_observation_protocol", Path(__file__).resolve().parents[2] / "scripts" / "qualify_observation_protocol.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_operator_receipts_bind_spec_profiles_and_sources(obs, tmp_path):
    adapter, _ = obs
    script = load_script()
    config = adapter.archive.root / "tranche_controller_config.json"
    out = tmp_path / "receipt.json"
    with pytest.raises(SystemExit, match="cite"):
        script.main(["receipt", "--protocol-id", R_ID, "--tranche-config", str(config), "--status", "qualified",
                     "--reviewer", "op", "--rationale", "r", "--out", str(out)])
    evidence = tmp_path / "smoke.json"
    evidence.write_text("{}")
    identity = tmp_path / "runtime_identity.json"
    identity.write_text(json.dumps(RUNTIME))
    script.main(["receipt", "--protocol-id", R_ID, "--tranche-config", str(config), "--status", "qualified",
                 "--reviewer", "op", "--rationale", "GPU smoke reviewed", "--evidence", str(evidence),
                 "--runtime-identity", str(identity), "--out", str(out)])
    receipt = protocols.verify_qualification(adapter, R_ID, {"qualification_receipt": str(out),
                                                             "qualification_sha256": file_sha256(out)})
    assert receipt["runtime_identity"] == RUNTIME and receipt["status"] == "qualified"
    with pytest.raises(SystemExit, match="overwrite"):
        script.main(["receipt", "--protocol-id", R_ID, "--tranche-config", str(config), "--status", "unqualified",
                     "--reviewer", "op", "--rationale", "r", "--out", str(out)])
    policy = tmp_path / "policy.json"
    script.main(["r-policy", "--profile-id", "r_pose_heuristic_cr050_dockq023_v1", "--status", "qualified",
                 "--reviewer", "op", "--rationale", "panel", "--evidence", str(evidence), "--out", str(policy)])
    record = {"frozen_input": {"r_pose_policy": {"profile_id": "r_pose_heuristic_cr050_dockq023_v1",
                                                 "qualification": {"path": str(policy), "sha256": file_sha256(policy)}}}}
    profile, qualified = ingest.r_policy(record)
    assert qualified and profile["contact_recovery_min"] == .5
    record["frozen_input"]["r_pose_policy"]["qualification"]["sha256"] = digest("tampered")
    assert ingest.r_policy(record) == (profile, False)
    assert ingest.r_policy({"frozen_input": {}}) == (None, False)


# ------------------------------------------------------------- end-to-end AF2 advisory ingest (CPU arrays)

def alternate_admitted(adapter, evidence, tmp_path):
    other = tmp_path / "alternate.pdb"
    write_pdb(other, shift=.5)
    candidate = next(c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == "g")
    add_final((adapter, candidate, None), "alt", path=other, ordinal=1)
    adapter.observe_generation(candidate, cumulative_gpu_h=0., final=True)
    evidence = reproject(adapter, evidence)
    admit(adapter, evidence, [item(ref_of(evidence), pid="canonical_af2_target_aligned", kind="af2_refold")], "p1", "dp1")
    evidence = reproject(adapter, evidence)  # the batch subject changed: an old snapshot would be stale
    alternate = admit(adapter, evidence, [item(ref_of(evidence, "alt"), pid="canonical_af2_target_aligned", kind="af2_refold", rid="a1")],
                      "p2", "dp2")["observation_requests"][0]
    return alternate["observation_id"]


def synthetic_report(out, frozen):
    from trex.af2_observation import json_sha256, recompute, save_observation
    from trex.af2_protocol import protocol_hash, refilter_protocol
    from trex.observations.structure import read_chains
    source = Path(frozen["path"])
    chains = read_chains(source)
    ref = np.asarray([r.ca for c in ("A", "B") for r in chains[c]])
    pred = ref.copy()
    pred[3:, 2] += 1.
    arrays = dict(plddt_0_1=np.array([.1, .1, .1, .8, 1.]), pae_A=np.full((5, 5), 2.), reference_CA=ref,
                  prediction_CA=pred, seq_mask=np.ones(5), reference_CA_mask=np.ones(5), target_length=np.array(3))
    ref37, pred37 = np.zeros((5, 37, 3)), np.zeros((5, 37, 3))
    ref37[:, 1], pred37[:, 1] = ref, pred
    mask = np.zeros((5, 37))
    mask[:, 1] = 1
    raw = recompute(arrays)
    raw["binder_scrmsd_ca"] = float(np.sqrt(np.square(pred[3:] - ref[3:]).sum(1).mean()))
    audit = save_observation(aux=dict(plddt=arrays["plddt_0_1"], pae=arrays["pae_A"], atom_positions=pred37, i_ptm=.5),
                             inputs=dict(seq_mask=arrays["seq_mask"], batch=dict(all_atom_positions=ref37, all_atom_mask=mask)),
                             target_length=3, input_pdb=source, reference_pdb=Path(frozen["reference_path"]),
                             target_chains="A", binder_chain="B", out_dir=out, native_metrics=raw,
                             prediction_frame="native_target_aligned")
    axes = recompute(dict(np.load(audit["confidence_file"])))
    prediction = out / "prediction.pdb"
    prediction.write_text(source.read_text())
    protocol = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)
    provenance = dict(weights={"fixture": "synthetic"}, runner_files={"fixture": "synthetic"})
    report = dict(input_pdb=str(source), target_chain="A", binder_chain="B", metric_audit=audit, observation_profile="canonical_af2_target_aligned",
                  native_metrics=dict(raw), metrics=dict(axes, iptm=.5, predicted_pdb=str(prediction)),
                  execution_input=dict(input_sha256=frozen["file_sha256"], seed=0, target_chain="A", binder_chain="B",
                                       observation_profile="canonical_af2_target_aligned", metric_reference_sha256=frozen["reference_sha256"]),
                  scoring_protocol=protocol, scoring_protocol_sha256=protocol_hash(protocol),
                  prediction_sha256=file_sha256(prediction), evaluator_provenance=provenance,
                  evaluator_provenance_sha256=json_sha256(provenance))
    (out / "af2_refilter_result.json").write_text(json.dumps(report))
    return report


def test_alternate_pose_af2_observation_end_to_end_is_advisory(obs, tmp_path, monkeypatch):
    from trex.af2_protocol import refilter_protocol
    from trex.campaign.runtime import WorkerSlot
    from trex.execution.worker_accounting import append_charged_result
    from trex.observations.backends import LAUNCH_SCHEMA, _write_launch, parse_af2
    from trex.output_parsers.types import ParserContext
    from trex.success_criteria import is_strict_success
    adapter, evidence = obs
    oid = alternate_admitted(adapter, evidence, tmp_path)
    candidate = next(c for c in adapter.observation_candidates() if c.config_delta["observation_id"] == oid)
    assert candidate.method_family == "observation_af2" and candidate.parent_result_id == "alt"
    adapter.guarded_dispatch(candidate, fake_launch(adapter, tmp_path))
    frozen = observation_ledger.records(adapter.ledger.read())[oid]["frozen_input"]
    out = tmp_path / "worker"
    _write_launch(out, {"schema": LAUNCH_SCHEMA, "family": "observation_af2", "candidate_id": candidate.candidate_id,
                        "observation_id": oid, "attempt": 1, "kind": "af2_refold", "protocol_id": "canonical_af2_target_aligned",
                        "input_sha256": frozen["file_sha256"], "reference_sha256": frozen["reference_sha256"],
                        "axes_profile": "canonical_af2_target_aligned", "expected_protocol": refilter_protocol(
                            "af2_refold", model_names=["model_1_multimer_v3"], num_recycles=3, use_initial_guess=True)})
    report = synthetic_report(out, frozen)
    context = ParserContext(target_id=adapter.target.target_id, runtime_bucket_id="fixture",
                            candidate_id=candidate.candidate_id, parent_ids=[candidate.candidate_id, "alt"])
    (row,) = parse_af2(out, context)
    assert not {"pLDDT", "iPAE", "binder_scRMSD"} & set(row.metrics)
    monkeypatch.setattr(adapter, "_verify_evaluator", lambda report: None)  # evaluator identity is tested elsewhere
    slot = WorkerSlot(0, "0", cand=candidate, out_dir=out, launched_at=time.time())
    append_charged_result(adapter.archive, slot, row, observed_at=time.time())
    adapter.settle(slot, cumulative_gpu_h=.01, final=True)
    record = observation_ledger.records(adapter.ledger.read())[oid]
    assert record["status"] == "complete" and len(record["evaluation_keys"]) == 1
    stored = next(r for r in adapter.archive.iter_records(ResultRecord) if r.bins.get("observation_id") == oid
                  and r.bins.get("evaluation_status") == "complete")
    assert set(stored.metrics) <= {"advisory_pLDDT", "advisory_iPAE", "advisory_binder_scRMSD",
                                   "advisory_target_frame_RMSD_A", "advisory_ipTM"}
    assert stored.metrics["advisory_pLDDT"] == pytest.approx(90.) and not is_strict_success(stored.metrics)
    obligations = adapter.ledger.read()["obligations"]
    assert record["evaluation_keys"][0] not in {o["evaluation_key"] for o in obligations.values()}
    assert len(obligations) == 1 and all(o["canonical_primary"] for o in obligations.values())
    tampered = dict(report, execution_input={**report["execution_input"], "input_sha256": digest("other")})
    (out / "af2_refilter_result.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError):
        parse_af2(out, context)


def test_restarted_controller_rebuilds_identical_observation_outbox(obs):
    from trex.execution.tranche_controller import TrancheController
    adapter, oid = admitted(obs)
    pending = []
    first = adapter.queue_evaluations(pending)
    frozen = json.loads((adapter.archive.root / "tranche_controller_config.json").read_text())
    restarted = TrancheController(adapter.archive, target=adapter.target, target_pdb=adapter.target_pdb, config=frozen)
    assert restarted.queue_evaluations([]) == first
    assert restarted.observation_candidates() == adapter.observation_candidates()
    assert len([c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == first[0]]) == 1


def test_linkage_request_needs_a_proton_design_input(obs, tmp_path, monkeypatch):
    from trex import campaign_objective
    patch_configured(monkeypatch, lambda *a: {"secondary_goals": [{
        "id": "condition", "description": "Compare configured energies.", "tools": [LINK_ID]}]})
    adapter, evidence = obs
    adapter.config["campaign"]["observation_protocols"][LINK_ID] = qualify(adapter, tmp_path, LINK_ID)
    evidence = reproject(adapter, evidence)
    assert evidence.task_context["observation_protocols"][LINK_ID]["executable"]
    with pytest.raises(ActionRejected) as error:
        admit(adapter, evidence, [item(ref_of(evidence), pid=LINK_ID, kind="energy_decomposition")], "l1", "dl1")
    assert error.value.code == "observation_input_invalid" and "Proton final with a design key" in error.value.reason


@pytest.mark.parametrize("source_change", [None, "wrong_family", "wrong_design_key"])
def test_independent_linkage_reads_exact_native_receipt_without_paired_admission(obs, tmp_path, source_change):
    from trex.observations.requests import ObservationRejected, _linkage
    adapter, _ = obs
    state = adapter.ledger.read()
    batch = state["batches"]["g"]
    assert batch.get("admission_mode") != "paired_block"
    row = {**batch["final_rows"][0], "design_key": digest("independent Proton output")}
    receipt = tmp_path / "independent_proton_receipt.json"
    receipt.write_text(json.dumps({"design_key": row["design_key"], "status": "complete",
        "selective_energy": -3., "interface_linkage_diagnostic": {
            "self": -1., "binder_neighbors": -.5, "target_neighbors": -1.5}}))
    source = {"method_family": "proton_pottsmpnn_redesign", "bins": {"proton_design_key": row["design_key"]},
              "artifacts": {"proton_receipt": str(receipt), "proton_receipt_sha256": file_sha256(receipt)}}
    if source_change == "wrong_family":
        source["method_family"] = "proteinmpnn"
    elif source_change == "wrong_design_key":
        source["bins"]["proton_design_key"] = digest("different output")
    def resolve(ref):
        assert ref == RecordRef(**row["source_ref"])
        return source
    call = lambda: _linkage(adapter, state, batch, row, {"protocol_id": LINK_ID},
        {"protocol_spec_sha256": protocols.spec_sha256(LINK_ID)}, SimpleNamespace(resolve=resolve))
    if source_change:
        with pytest.raises(ObservationRejected, match="not the matching Proton final"):
            call()
    else:
        result = call()
        assert result["family"] is None and result["cap_gpu_h"] == 0
        assert result["decomposition"]["sum_residual"] == 0
        assert result["decomposition"]["selective_energy"] == -3.
        assert result["frozen"]["design_key"] == row["design_key"]


def test_prepared_worker_script_runs_with_exported_shell_functions_in_environment(tmp_path):
    """Cluster batch environments can carry exported Lmod functions (BASH_FUNC_ml%%). The
    mouse/R worker.sh must still execute and pass every real variable unchanged."""
    import subprocess
    from types import SimpleNamespace
    script = load_script()
    out = tmp_path / "out.txt"
    command = SimpleNamespace(cwd=tmp_path, argv=["bash", "-c", 'printf "%s|%s" "$FOO" "$WITH_SPACE" > out.txt'],
                              environment={"FOO": "bar", "WITH_SPACE": "a b'c",
                                           "BASH_FUNC_ml%%": "() {  module ml \"$@\"\n}",
                                           "BASH_FUNC_module%%": "() { eval x\n}"})
    worker = tmp_path / "worker.sh"
    script._shell(command, worker)
    assert "BASH_FUNC" not in worker.read_text()
    subprocess.run(["bash", str(worker)], check=True, env={"PATH": "/usr/bin:/bin"})
    assert out.read_text() == "bar|a b'c"
