"""Exact published discoveries can fund one independent generator lease using the ordinary outbox."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.evaluation_policy import record_binding
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.execution.su_repeat import record_su_publication, try_su_repeat
from trex.execution.tranches import MAX_ATTEMPTS, TrancheLedger, unfilled_round_reserve
from trex.identity import RecordRef, digest
from trex.schemas import ActionCandidate, ResultRecord, to_jsonable
from trex.tests.fixtures.campaign_control import action, bridge, built, campaign, launch
from trex.tests.fixtures.sequence_tranches import row


def ref(adapter, record):
    return RecordRef(adapter.origin, "result", record.result_id, digest(to_jsonable(record))).to_dict()


@pytest.fixture
def successful(campaign, request, monkeypatch):
    adapter, evidence = campaign
    _, generator = built(evidence)
    if getattr(request, "param", None) == "parentless":
        capability = {"executable": True, "requires_parent_pdb": False, "runtime_bucket_id": "fixture",
                      "native_parameters": {"binder_length": {"type": "integer"}, "num_samples": {"type": "integer"}},
                      "output_bound_semantics": {"kind": "qualified_exact_parameter_bound",
                                                 "parameter": "num_samples", "default": 2}}
        monkeypatch.setattr(runtime, "capabilities", lambda _: {"rfd4_proteina": capability})
        evidence = replace(evidence, task_context=runtime.project(adapter, replace(evidence, task_context={})))
        generator = replace(generator, candidate_id="original-root", method_family="rfd4_proteina",
                            parent_result_id=None, config_delta={"binder_length": 61, "num_samples": 2},
                            intent_contract={"snapshot_id": evidence.task_context["snapshot_id"],
                                             "execution_parent_ref": None, "frozen_parent": None})
    adapter.archive.append(generator)
    approve = action(evidence, generator)
    apply_actions(adapter, evidence.task_context, [approve], [generator], decision_id="source-wave",
                  selected_launches=[launch(generator)])
    runtime.queue_approved_generation(adapter, [])
    bid = generator.candidate_id
    ledger = adapter.ledger
    ledger.dispatch_generation(bid, token="generation-token")
    parents = [bid] + ([generator.parent_result_id] if generator.parent_result_id else [])
    native = ResultRecord("native-final", parents, adapter.target.target_id,
                          generator.method_family, {}, .02, "ok")
    adapter.archive.append(native)
    final = row(ledger, 1)
    final["source_ref"] = ref(adapter, native)
    ledger.offer(bid, rows=[final])
    ledger.charge_generation(bid, cumulative_gpu_h=.02, final=True)
    evaluator, = adapter.evaluation_candidates()
    adapter.archive.append(evaluator)
    oid = evaluator.config_delta["tranche_obligation_id"]
    key = digest("evaluation")
    record = ResultRecord("strict-founder", [evaluator.candidate_id, native.result_id], adapter.target.target_id,
                          "structure_refilter", {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": .5}, .01, "ok",
                          {**record_binding(adapter.evaluation_policy), "archive_id": adapter.origin,
                           "observation_profile": adapter.observation_profile,
                           "canonical_primary": "true", "canonical_evaluation_class": "strict",
                           "evaluation_status": "complete", "refilter_role": "canonical_score_conversion",
                           "refilter_source": native.result_id, "tranche_obligation_id": oid,
                           "molecule_key": final["molecule_key"], "evaluation_key": key})
    adapter.archive.append(record)
    ledger.claim_evaluation(oid, token="af2-token")
    ledger.finish_evaluation(oid, token="af2-token", cumulative_gpu_h=.01, evaluation_key=key,
                             receipt_ref=ref(adapter, record))
    discovery = replace(evidence, tick_id="tick005", run_su_count=1, run_su_hwm=1, run_su_hwm_delta=1,
                        su_basis="trusted", foldseek_su_status="ok", foldseek_su_coverage=1.,
                        su_anchor_result_id=record.result_id, su_anchor_tick=5)
    adapter.archive.append(discovery)
    return adapter, generator, discovery


def test_repeat_preserves_source_cap_and_parent_and_recovers_outbox(successful):
    adapter, source, evidence = successful
    ledger = adapter.ledger
    # The original lease has finished and cannot authorize this reservation.
    def earlier(state):
        b = state["batches"][source.candidate_id]
        b["lease_expires_at"] = 1.
    ledger._mutate("fixture", {}, earlier)
    before = ledger.read()
    launch = try_su_repeat(adapter, evidence, tick_id="tick006")
    assert launch and launch.candidate_id != source.candidate_id and launch.system_reason and launch.mode is None
    cid = launch.candidate_id
    state = ledger.read()
    batch = state["batches"][cid]
    assert batch["cap_gpu_h"] == .1 and batch["charged_gpu_h"] == 0. and batch["lease_revision"] == 1
    assert batch["lease_expires_at"] > batch["approved_at"]
    assert batch["approved_candidate"] == to_jsonable(replace(source, candidate_id=cid))
    assert len(state["obligations"]) == len(before["obligations"]) and state["claims"] == before["claims"]
    assert "approval_action" not in batch
    decision = state["scientific_decisions"][batch["wave_request_id"]]
    assert decision["actions"] == [] and decision["system_action"]["action"] == "su_repeat"
    assert decision["approved_candidate_ids"] == [cid]
    assert batch["su_repeat_origin"]["source_candidate_id"] == source.candidate_id
    first = state["rounds"][batch["round_ids"][0]]
    assert first["quota"] == 1 and unfilled_round_reserve(state, first) == state["L_cap_gpu_h"] * MAX_ATTEMPTS
    restored = SimpleNamespace(archive=Archive(adapter.archive.root), ledger=TrancheLedger(ledger.root),
                               origin=adapter.origin, target=adapter.target, observation_profile=adapter.observation_profile)
    assert try_su_repeat(restored, evidence, tick_id="tick007") is None
    pending = []
    runtime.queue_approved_generation(restored, pending)
    assert pending == [cid]
    assert sum(c.candidate_id == cid for c in restored.archive.iter_records(ActionCandidate)) == 1
    ledger.dispatch_generation(cid, token="repeat-token")
    ledger.offer(cid, rows=[row(ledger, 1), row(ledger, 2), row(ledger, 3)])
    ledger.charge_generation(cid, cumulative_gpu_h=.01, final=True, full_launch_evaluation=False)
    state = ledger.read()
    assert ledger._launch_evidence(state, cid)["required_canonical_evaluations"] == 1
    assert len(state["obligations"]) == len(before["obligations"]) + 1


def test_concurrent_repeat_returns_one_launch(successful):
    adapter, source, evidence = successful
    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = list(workers.map(lambda tick: try_su_repeat(adapter, evidence, tick_id=tick),
                                         ["tick006", "tick007"]))
    assert sum(item is not None for item in (first, second)) == 1


@pytest.mark.parametrize("failure", ["unpublished", "partial", "carried", "merged",
                                     "ambiguous_candidate", "conflicting_receipt", "unhealthy",
                                     "stop", "source_stop", "deadline", "insufficient_with_retries"])
def test_repeat_fails_closed_without_a_new_commit(successful, failure):
    adapter, source, evidence = successful
    ledger = adapter.ledger
    if failure == "unpublished":
        evidence = replace(evidence, tick_id="unpublished")
    elif failure in {"partial", "carried", "merged"}:
        updates = {"partial": {"foldseek_su_coverage": .5}, "carried": {"su_basis": "carried_forward"},
                   "merged": {"run_su_count": 0}}[failure]
        adapter.archive.append(replace(evidence, tick_id="tick007", **updates))
    elif failure == "ambiguous_candidate":
        adapter.archive.append(replace(source, config_delta={}))
    else:
        def change(state):
            if failure == "conflicting_receipt":
                receipt = next(iter(state["obligations"].values()))["receipt_ref"]
                receipt["row_sha256"] = digest("unrelated")
            if failure == "unhealthy":
                state["evaluator_health"] = "unverified"
            if failure == "stop":
                state["scientific_stop_requested"] = True
            if failure == "source_stop":
                state["batches"][source.candidate_id]["stop_requested"] = True
            if failure == "deadline":
                state["allocation_deadline_epoch"] = 1
            if failure == "insufficient_with_retries":
                state["L_reservation"] = "measured"
                state["total_gpu_h"] = state["spent_gpu_h"] + .1 + .5 * state["L_cap_gpu_h"]
        ledger._mutate("fixture", {}, change)
    before = ledger.read()
    assert try_su_repeat(adapter, evidence, tick_id="tick008") is None
    assert ledger.read() == before


def test_reclustering_with_no_gain_keeps_last_confirmed_discovery_once(successful):
    adapter, source, first = successful
    assert record_su_publication(adapter, first) == first.su_anchor_result_id
    changed = replace(first, tick_id="tick006", su_anchor_result_id="different-founder", run_su_hwm_delta=0)
    adapter.archive.append(changed)
    assert record_su_publication(adapter, changed) == first.su_anchor_result_id
    launched = try_su_repeat(adapter, changed, tick_id="tick007")
    origin = adapter.ledger.read()["batches"][launched.candidate_id]["su_repeat_origin"]
    assert origin["evidence_tick"] == first.tick_id and origin["latest_evidence_tick"] == changed.tick_id
    assert origin["receipt_ref"]["local_id"] == first.su_anchor_result_id
    assert origin["source_candidate_id"] == source.candidate_id
    assert try_su_repeat(adapter, changed, tick_id="tick008") is None


@pytest.mark.parametrize("successful", ["parentless"], indirect=True)
def test_selected_id_projection_preserves_realized_length_and_leaves_sibling_outbox(successful):
    adapter, source, evidence = successful
    other = replace(source, candidate_id="unpublished-peer")
    apply_actions(adapter, evidence.task_context, [action(evidence, other)], [other],
                  decision_id="parallel-planner", selected_launches=[launch(other)])
    selected = try_su_repeat(adapter, evidence, tick_id="tick006")
    pending = []
    runtime.queue_approved_generation(adapter, pending, candidate_ids=(selected.candidate_id,))
    rows = {c.candidate_id: c for c in adapter.archive.iter_records(ActionCandidate)}
    assert pending == [selected.candidate_id] and other.candidate_id not in rows
    repeated = rows[selected.candidate_id]
    assert replace(repeated, candidate_id=source.candidate_id) == source
    assert repeated.config_delta == {"binder_length": 61, "num_samples": 2}


def test_ranked_startup_budget_can_be_repeated_without_a_model_continue(successful):
    adapter, source, evidence = successful
    def mark_ranked(state):
        batch = state["batches"][source.candidate_id]
        decision = state["scientific_decisions"][batch["wave_request_id"]]
        system = {**batch["approval_action"], "action": "ranked_start", "source_decision_id": "prior"}
        batch["approval_action"] = system
        decision.update(actions=[], system_action=system)
    adapter.ledger._mutate("fixture_ranked_start", {}, mark_ranked)
    approved = try_su_repeat(adapter, evidence, tick_id="tick006")
    batch = adapter.ledger.read()["batches"][approved.candidate_id]
    assert batch["cap_gpu_h"] == .1 and batch["su_repeat_origin"]["source_candidate_id"] == source.candidate_id


@pytest.mark.parametrize("successful", ["parentless"], indirect=True)
def test_supervisor_tail_repeat_inherits_the_source_initial_quota(successful):
    adapter, source, discovery = successful
    ledger = adapter.ledger
    ledger._mutate("fixture", {}, lambda state: state.update(evaluation_tail_policy="supervisor"))
    launch = try_su_repeat(adapter, discovery, tick_id="tick006")
    state = ledger.read()
    batch = state["batches"][launch.candidate_id]
    source_quota = state["rounds"][state["batches"][source.candidate_id]["round_ids"][0]]["quota"]
    assert source_quota == 2
    assert state["rounds"][batch["round_ids"][0]]["quota"] == batch["su_repeat_origin"]["initial_quota"] == source_quota
