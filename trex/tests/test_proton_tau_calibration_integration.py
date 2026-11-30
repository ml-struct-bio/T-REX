"""Tau calibration, blinding, evaluation keys, receipt binding and the controller loop working together.

1. One accounting path for tau-calibration repeats.
2. Blinded lambda>0 values never reach the prompt, any lookup/page of the snapshot,
   decision episodes, the archived context or the export (bounded view + paging).
3. One evaluation-key rule with exact per-seed keys; advisory seeds never strict/SU.
4. An unbound profile-bound Proton receipt is configuration-class; a fresh production
   start refuses it (and leaves no ledger), a resume keeps the reservation on a recoverable cause.
5. One controller loop: calibration repeats at canonical-L priority, drained at stop, and part
   of the planning signature.

CPU only: synthetic three-chain campaign (``test_proton_prospective_tau_end_to_end``), fixture AF2 readers.
"""
import inspect
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.execution import tranches as T
from trex.identity import digest, molecule_key
from trex.observations import ledger as observation_ledger
from trex.proton import blinding, tau_calibration, tau_operator
from trex.schemas import ActionCandidate, ResultRecord
from trex.tests.fixtures import proton_prospective_tau_end_to_end as e2e
from trex.tests.fixtures.tranche_controller import bridge  # noqa: F401 - fixture

# Distinctive lambda>0 L values: never equal to a parent/lambda0/filler value of the fixture.
SECRET_L = {"pLDDT": 83.1415926, "iPAE": 0.2718281, "scRMSD": 1.6180339, "ipTM": 0.7071067}
SECRET_TEXT = ("83.14159", "0.27182", "1.61803", "0.70710", "0.83141")
PER_REPEAT = 2 * 60 / 3600  # L attempt cap (60 s) x MAX_ATTEMPTS


def _campaign(tmp_path, monkeypatch):
    c = e2e.Campaign(tmp_path, monkeypatch)
    parent = e2e.admit_parent(c)
    for name, (binder, _) in e2e.FILLERS.items():
        c.complete_L(c.generator(name, binder), {"pLDDT": 85., "iPAE": .35, "scRMSD": 2.2, "ipTM": .9}, name)
    original = c.complete_L

    def complete_L(record, metrics, name):  # lambda>0 arms get the distinctive values
        positive = float(record.bins.get("proton_lambda", "0")) > 0
        return original(record, dict(SECRET_L) if positive else metrics, name)
    c.complete_L = complete_L
    group, arms = e2e.run_block(c, parent)
    c.complete_L = original
    return c, parent, group, arms


@pytest.fixture
def blinded(tmp_path, monkeypatch):
    return _campaign(tmp_path, monkeypatch)


# --------------------------------------------------------------------------- 1. accounting

def test_calibration_repeats_have_exactly_one_accounting_path(blinded):
    c, parent, group, arms = blinded
    ledger = c.controller.ledger
    state = ledger.read()
    pending = tau_calibration.ph_calibration_pending(state)
    assert pending == pytest.approx(6 * PER_REPEAT)  # parent 2 + matched lambda0 2x2, from the block reservation
    usage, commitment, reserved = T._ph_usage(state), T._ph_commitment(state), T._reserved(state)
    without = {**state, "ph_tau_blinding": None}  # same ledger without the calibration commitment
    assert usage["gpu_h"] - T._ph_usage(without)["gpu_h"] == pytest.approx(pending)
    assert usage["cpu_core_h"] - T._ph_usage(without)["cpu_core_h"] == pytest.approx(pending * 4)
    assert reserved - T._reserved(without) == pytest.approx(pending)
    assert commitment["gpu_h"] - T._ph_commitment(without)["gpu_h"] == pytest.approx(pending)
    spent = state["spent_gpu_h"]

    created = c.controller.maintain()["ph_tau"]["dispatch"]["admitted"]
    state = ledger.read()
    records = tau_calibration.records(state)
    assert sorted(records) == sorted(created) and len(created) == 6
    assert {r["cost_lane"] for r in records.values()} == {"ph"}  # ledger add(..., cost_lane="ph")
    assert tau_calibration.ph_calibration_pending(state) == 0
    # Admission moves the amount from pending to the records: neutral everywhere (never counted twice).
    assert T._ph_usage(state) == pytest.approx(usage)
    assert T._ph_commitment(state) == pytest.approx(commitment)
    assert T._reserved(state) == pytest.approx(reserved)
    assert tau_calibration.ph_calibration_usage(state)["gpu_h"] == pytest.approx(pending)
    assert state["spent_gpu_h"] == pytest.approx(spent)

    # The out-of-band charge path refuses a controller-dispatched repeat (it is charged by its record).
    oid = sorted(records)[0]
    with pytest.raises(ValueError, match="charged by their observation record"):
        ledger.charge_ph_auxiliary(charge_id=f"calibration:{oid}", gpu_h=.01, cpu_core_h=.04,
                                   receipt_sha256=digest("r"), kind="calibration", basis="measured")
    assert ledger.read()["spent_gpu_h"] == pytest.approx(spent)

    # A repeat that overruns its attempt cap: charged once, per-lease pH overrun, retried (transient).
    cap = records[oid]["attempt_cap_gpu_h"]
    observation_ledger.claim(ledger, oid, token="tok_overrun")
    observation_ledger.finish(ledger, oid, token="tok_overrun", cumulative_gpu_h=1.5 * cap,
                              failure_reason="fixture timeout", failure_class="timeout")
    state = ledger.read()
    overrun = state["lease_overruns"][f"observation:{oid}:1"]
    assert overrun["lane"] == "ph" and overrun["excess"] == pytest.approx(.5 * cap)
    assert state["spent_gpu_h"] == pytest.approx(spent + 1.5 * cap)
    assert T._overrun_excess(state)["ph_gpu_h"] == pytest.approx(.5 * cap)
    # Excess cost remains charged, but a settled overrun needs no manual acknowledgment.
    assert T.generation_block_reason(state) is None
    assert not overrun.get("acknowledged")

    # Settled through the real observation path: each repeat charged once into spent_gpu_h.
    done = e2e.run_repeats(c)
    assert len(done) == 6
    state = ledger.read()
    assert state["spent_gpu_h"] == pytest.approx(spent + 1.5 * cap + 6 * .002)
    assert all(not r["reserved_gpu_h"] for r in tau_calibration.records(state).values())
    assert T._ph_usage(state)["gpu_h"] == pytest.approx(usage["gpu_h"] - 6 * PER_REPEAT + 1.5 * cap + 6 * .002)
    assert not [k for k in state.get("ph_auxiliary_costs", {}) if k.startswith("calibration:")]


def test_released_never_started_block_commits_and_calibrates_nothing(blinded):
    c, parent, group, arms = blinded
    state = c.controller.ledger.read()
    batch = state["batches"]["block_H"]
    batch.update(final_rows=[], dispatch_state="released_unstarted", charged_gpu_h=0.,
                 release={"process_absence": "never_dispatched"})
    assert T.never_started(batch)
    assert tau_calibration.ph_calibration_pending(state) == 0
    assert tau_calibration.members(state)["members"] == []
    contract = batch["paired_contract"]
    # A new block of the same parent commits the parent's repeats again (the old one never ran).
    assert tau_calibration.block_calibration_gpu_h(state, contract) == pytest.approx(6 * PER_REPEAT)


def test_parent_without_a_campaign_L_obligation_holds_no_pending_repeats(blinded):
    """A block whose parent has no canonical L obligation in this ledger (an imported root)
    is not a calibration member (members() lists it unresolved, nothing is dispatched for it), so
    its parent repeats must not stay pending in the pH commitment for the rest of the campaign."""
    c, parent, group, arms = blinded
    ledger = c.controller.ledger
    foreign = digest({"archive_id": "imported-archive", "kind": "result", "local_id": "root"})
    ledger._mutate("fixture_imported_root", {},
                   lambda s: s["batches"]["block_H"]["paired_contract"].update(origin_parent_key=foreign))
    state = ledger.read()
    panel = tau_calibration.members(state)
    assert [u["reason"] for u in panel["unresolved"]] == ["parent_canonical_L_obligation_unresolved"]
    assert {m["role"] for m in panel["members"]} == {"matched_lambda0"}
    assert tau_calibration.ph_calibration_pending(state) == pytest.approx(4 * PER_REPEAT)  # matched lambda0 only
    created = c.controller.maintain()["ph_tau"]["dispatch"]["admitted"]
    assert len(created) == 4
    assert tau_calibration.ph_calibration_pending(ledger.read()) == 0  # nothing left pending forever


# --------------------------------------------------------------------------- 2. blinding surface

GEOMETRY_REVIEW = {"enabled": True, "rule_profile": "structural_geometry_rules_v1"}


def _project(c, monkeypatch, tick="merge_tick"):
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    from Bio.SeqUtils import seq1
    from trex.output_identity import chain_sequences
    from trex.tests.fixtures.selected_goals import bind_tools
    sequence = seq1("".join(next(iter(chain_sequences(c.controller.target_pdb).values()))))
    bind_tools(monkeypatch, c.tmp / "selected_target_context.json", sequence, c.target.target_id, [runtime.PROTON_FAMILY])
    cap = {"executable": True, "requires_parent_pdb": True, "operator_id": "proteinmpnn_redesign_default",
           "lane_id": "redesign", "resource_class": "low", "runtime_bucket_id": "fixture",
           "native_parameters": {"num_sequences": {"type": "integer", "minimum": 1, "maximum": 100}},
           "output_bound_semantics": {"kind": "qualified_exact_parameter_bound", "parameter": "num_sequences",
                                      "default": 2}}
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: {"proteinmpnn_redesign": dict(cap), runtime.PROTON_FAMILY: {"executable": False, "native_parameters": {}}})
    c.controller.config["campaign"] = {"observation_protocols": {
        "canonical_af2_binder_aligned": {"kind": "af2_refold", "qualified": True}}, "geometry_review": GEOMETRY_REVIEW}
    evidence = replace(_empty_evidence(), target_id=c.target.target_id, tick_id=tick)
    context = runtime.project(c.controller, evidence, slots=1)
    return runtime, replace(evidence, task_context=context), context


def _every_lookup(runtime, adapter, context) -> list:
    """Resolve every snapshot row (full form when it fits) and page every field of every row."""
    path = adapter.archive.root / "evidence_snapshots" / f"{context['snapshot_id']}.json"
    out = []
    for entry in json.loads(path.read_text())["entries"]:
        ref, row = entry["ref"], entry["row"]
        try:
            out.append(runtime.resolve_context_refs(adapter, context, [ref]))
        except ValueError as exc:
            assert "byte limit" in str(exc)
        for field, value in (row.items() if isinstance(row, dict) else []):
            if not isinstance(value, (list, dict)):
                out.append(runtime.resolve_context_refs(adapter, context, [
                    {"ref": ref, "field": field, "offset": 0, "limit": 1}]))
                continue
            offset = 0
            while True:
                [page] = runtime.resolve_context_refs(adapter, context, [
                    {"ref": ref, "field": field, "offset": offset, "limit": 16}])
                out.append(page)
                if page["next_offset"] is None:
                    break
                offset = page["next_offset"]
    return out


def _forbidden(c, state):
    current = blinding.view(state)
    keys = [state["obligations"][oid]["evaluation_key"] for oid in current["obligations"]]
    rows = [f"L_arm_{lam}_{seed}" for (lam, seed) in e2e.ARM_SEQUENCES if lam > 0]
    return [*SECRET_TEXT, *keys, *rows]


def _assert_absent(text, forbidden, where):
    found = [f for f in forbidden if f in text]
    assert not found, f"blinded lambda>0 value/ref {found[:3]} reached {where}"


@pytest.mark.slow
def test_blinded_values_never_reach_prompt_lookup_episodes_archive_or_export(tmp_path, monkeypatch):
    # A timestamp must not accidentally match a secret metric's numeric prefix.
    monkeypatch.setattr(e2e.time, "time", lambda: 1_700_000_000.0)
    c, parent, group, arms = _campaign(tmp_path, monkeypatch)
    from trex import planner, supervisor
    from trex.decision_context import core_view, prompt_view
    from trex.execution.campaign_runtime import archived_context
    # A committed decision over the paired block, so a decision episode covers its obligations.
    c.controller.ledger._mutate("fixture_decision", {}, lambda state: state.setdefault("scientific_decisions", {})
                                .update({"fixture_decision": {"actions": [], "approved_candidate_ids": ["block_H"],
                                                              "snapshot_id": digest("fixture")}}))
    state = c.controller.ledger.read()
    assert blinding.view(state)["active"] and len(blinding.view(state)["obligations"]) == 6
    forbidden = _forbidden(c, state)
    # Automated geometry receipts exist for both a blinded lambda>0 L and a visible lambda0 L
    # (geometry is still computed while blinded); only the visible one may show.
    from trex.observations import geometry
    rules = geometry.protocols.geometry_rule_profile(GEOMETRY_REVIEW["rule_profile"])
    visible_oid = next(row["obligation_id"] for row in state["batches"]["block_H"]["final_rows"]
                       if row["obligation_id"] not in blinding.view(state)["obligations"])
    for oid, marker in ((sorted(blinding.view(state)["obligations"])[0], 83.1415926),
                        (visible_oid, "visible_lambda0_geometry_marker")):
        obligation = state["obligations"][oid]
        body = {"schema": geometry.SCHEMA, "obligation_id": oid, "canonical_evaluation_result_ref": obligation["receipt_ref"],
                "status": "review_required", "rule_profile": rules, "flags_definition": {},
                "flags": {"canonical_L_prediction": {"configured_cleft_engaged": True, "occupied_cleft_index": 2,
                                                     "protomers_contacted": ["A", "C"], "fixture_marker": marker},
                          "frozen_design_input": {}}}
        path = geometry.receipt_path(c.controller, obligation, rules)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body))
    # Sanity: the secrets exist in the archive (so absence below is a real filter, not an empty fixture).
    archive_text = (c.root / "result_records.jsonl").read_text()
    assert all(s in archive_text for s in ("83.1415926", "L_arm_0.3_0"))

    runtime, evidence, context = _project(c, monkeypatch)
    assert context["geometry_reviews"]["status"] == "measured"
    assert "visible_lambda0_geometry_marker" in json.dumps(_every_lookup(runtime, c.controller, context))
    _assert_absent(json.dumps(context, default=str), forbidden, "the projected decision context")
    episodes = context["decision_episode_memory"]
    assert episodes and any(e["decision_id"] == "fixture_decision" for e in episodes)
    _assert_absent(json.dumps(archived_context(context), default=str), forbidden, "the archived context")
    view = prompt_view(context)
    for role, prompt in (("planner", planner.build_user_prompt(evidence, [], [])),
                         ("supervisor", supervisor.build_user_prompt(evidence, [], []))):
        _assert_absent(prompt, forbidden, f"the {role} prompt")
    _assert_absent(json.dumps(core_view(view, supervisor=False), default=str), forbidden, "the packed core")
    pages = _every_lookup(runtime, c.controller, context)
    assert len(pages) > len(context["detail_refs"])  # every row resolved and every field paged
    _assert_absent(json.dumps(pages, default=str), forbidden, "a snapshot lookup/page")
    indexes = context["context_indexes"]
    assert {"input_rows", "decision_episodes", "paired_proton_groups"} <= set(indexes)
    # Withheld results are counted, never valued.
    assert context["ph_tau"]["lambda_positive_results"]["totals"]["L_complete"] == 6
    [shown] = [g for g in context["paired_proton_groups"] if g["comparison_group_id"] == group]
    assert shown["blinding"]["arms_withheld"] == 6

    # After the operator's prospective freeze the same surfaces show the values (the check is not vacuous).
    c.controller.maintain()
    e2e.run_repeats(c)
    c.controller.maintain()
    tau_operator.freeze(c.root, tau=e2e.TAU, reviewer="user", rationale="lambda0 Delta_redesign and floors reviewed")
    runtime, evidence, context = _project(c, monkeypatch, tick="after_freeze")
    text = json.dumps(context, default=str)
    assert "83.1415926" in text and "L_arm_0.3_0" in text


# --------------------------------------------------------------------------- 3. seed keys

def test_calibration_seed_keys_are_exact_per_seed_and_never_strict_or_su(blinded):
    from trex.evidence.attribution import is_canonical_su_record
    from trex.identity import af2_evaluation_key as canonical_rule
    from trex.observations.identity import af2_evaluation_key as observation_rule
    c, parent, group, arms = blinded
    c.controller.maintain()
    e2e.run_repeats(c)
    state = c.controller.ledger.read()
    rows = {r.result_id: r for r in c.archive.iter_records(ResultRecord)}
    by_member = {}
    for oid, record in tau_calibration.records(state).items():
        seed = record["frozen_input"]["evaluator_seed"]
        assert record["request_identity"]["seeds"] == [seed] and record["status"] == "complete"
        body = json.loads(Path(record["receipt"]["path"]).read_text())
        report = json.loads(Path(rows[record["receipt"]["result_ref"]["local_id"]]
                                 .artifacts["af2_report_path"]).read_text())
        args = dict(molecule_key=record["molecule_key"], target=record["frozen_input"]["target_profile"],
                    input_pose_sha256=record["frozen_input"]["pose_sha256"], audit=report["metric_audit"],
                    reference_pose_sha256=record["frozen_input"]["reference_identity"]["pose_sha256"],
                    evaluator=c.controller.evaluator)
        assert body["evaluation_keys"] == [observation_rule(**args, seed=seed)]
        assert observation_rule(**args, seed=seed) == canonical_rule(
            molecule=args["molecule_key"], target_profile=args["target"], input_pose_sha256=args["input_pose_sha256"],
            audit=args["audit"], reference_pose_sha256=args["reference_pose_sha256"], evaluator=args["evaluator"],
            seed=seed)  # one rule
        assert observation_rule(**args, seed=0) not in body["evaluation_keys"]  # never a seed-0 (canonical) key
        row = rows[record["receipt"]["result_ref"]["local_id"]]
        assert row.bins["canonical_primary"] == "false" and row.bins["strict_or_SU"] == "false"
        assert not any(k in row.metrics for k in ("pLDDT", "iPAE", "binder_scRMSD"))  # calibration_* only
        assert not is_canonical_su_record(row)
        by_member.setdefault(record["calibration"]["seed0_obligation_id"], {})[seed] = (
            record["request_key"], body["evaluation_keys"][0])
    assert len(by_member) == 3
    for seeds in by_member.values():
        assert set(seeds) == {1, 2}
        assert seeds[1][0] != seeds[2][0] and seeds[1][1] != seeds[2][1]


# --------------------------------------------------------------------------- 4. unbound profile-bound receipt

def test_unbound_modern_receipt_is_configuration_class_and_refused_at_fresh_start(tmp_path, bridge, monkeypatch):
    from trex.af2_observation import file_sha256
    from trex.execution import campaign_runtime, tranche_controller
    from trex.proton.profiles import FROZEN_SHA256, STRUCTURAL_OFF_PROFILE_ID
    from trex.tests.fixtures.proton_lane_failure_boundaries import PROTON, production_config
    # Real classification: an unbound profile-bound receipt that was read and verified is configuration-class;
    # the same receipt temporarily unreadable is a recoverable (transient) cause.
    runtime_file = tmp_path / "runtime.bin"
    runtime_file.write_text("runtime")
    plugin = SimpleNamespace(availability="available", runtime_bucket_id="fixture", default_operator_id="proton",
                             default_lane_id="ph_paired_pilot", default_cost_class="diagnostic")
    modern = SimpleNamespace(target_profile={"t": 1}, evaluator={"e": 1}, observation_profile="canonical_af2_binder_aligned",
                          config={"mode": "campaign_production",
                                  "proton": {"solver_profile_sha256": FROZEN_SHA256[STRUCTURAL_OFF_PROFILE_ID]}})
    receipt = tmp_path / "unbound.json"
    receipt.write_text(json.dumps({"schema": "trex.method-qualification.v1", "method_family": PROTON,
                                   "target_profile_sha256": digest({"t": 1}), "evaluator_profile_sha256": digest({"e": 1}),
                                   "runtime_files": {str(runtime_file): file_sha256(runtime_file)}, "status": "qualified",
                                   "scope": "fixture", "native_parameters": {}, "output_bound_semantics": {},
                                   "control_support": None}))
    entry = {"qualification_receipt": str(receipt), "qualification_sha256": file_sha256(receipt)}
    unbound = campaign_runtime._proton_capability(modern, {PROTON: plugin}, entry)
    assert unbound["unavailable_class"] == "configuration"
    assert unbound["unavailable_reason"].startswith("qualification_receipt_lacks_solver_profile_sha256")
    receipt.rename(tmp_path / "moved.json")
    transient = campaign_runtime._proton_capability(modern, {PROTON: plugin}, entry)
    assert transient["unavailable_class"] == "recoverable"
    assert transient["unavailable_reason"].startswith("qualification_or_runtime_drift")

    adapter, _, _ = bridge
    config = production_config(adapter, tmp_path, monkeypatch)
    config["proton"] = {"limits": {"gpu_h": .5, "cpu_core_h": 8., "total_cpu_core_h": 16., "max_gpu_fraction": .1},
                        "L_cpu_threads": 4, "release_on_lane_unavailable_after_s": 1800}
    config["campaign"]["capabilities"] = {PROTON: {"qualification_receipt": "x", "qualification_sha256": digest("x")}}
    monkeypatch.setattr(campaign_runtime, "capabilities",
                        lambda a: {"fixture": {"executable": True}, PROTON: {**unbound}})
    for _ in range(2):  # a refused fresh start leaves no ledger, so a retry is refused again
        with pytest.raises(ValueError, match="remove the pH lane before starting"):
            tranche_controller.TrancheController(Archive(tmp_path / "fresh"), target=adapter.target,
                                                 target_pdb=adapter.target_pdb, config=config)
        assert not (tmp_path / "fresh" / "sequence_tranches.json").exists()
        assert not (tmp_path / "fresh" / "tranche_controller_config.json").exists()

    # Resume with a transient (recoverable) cause: started, and the review keeps the pH reservation
    # (a persistence episode) instead of releasing it.
    monkeypatch.setattr(campaign_runtime, "capabilities",
                        lambda a: {"fixture": {"executable": True}, PROTON: {**transient}})
    tranche_controller.TrancheController(Archive(tmp_path / "run"), target=adapter.target,
                                         target_pdb=adapter.target_pdb, config=config)
    resumed = tranche_controller.TrancheController(Archive(tmp_path / "run"), target=adapter.target,
                                                   target_pdb=adapter.target_pdb, config=config)
    context = {"capabilities": {PROTON: {**transient}}, "parent_supply": {}, "snapshot_id": digest("s")}
    now = time.time()
    assert resumed.review_ph_reservation(context, now=now) is None
    assert resumed.review_ph_reservation(context, now=now + 60) is None
    state = resumed.ledger.read()
    assert not state.get("ph_reservation_release") and state["ph_lane_unavailable"]["since"] == pytest.approx(now)
    # The configuration class (frozen config + hash-pinned receipt cannot change on resume) releases.
    context["capabilities"][PROTON] = {**unbound}
    released = resumed.review_ph_reservation(context, now=now + 120)
    assert released and resumed.ledger.read()["ph_reservation_release"]["reason"] == "lane_unavailable"


# --------------------------------------------------------------------------- 5. one loop

def test_calibration_repeats_share_the_canonical_l_loop_and_drain(blinded):
    from trex import campaign_entry, controller as main
    c, parent, group, arms = blinded
    signature = blinding.planning_signature(c.controller.ledger.read())
    c.controller.maintain()
    assert blinding.planning_signature(c.controller.ledger.read()) != signature  # blinded completions recorded
    pending = []
    c.controller.queue_evaluations(pending)
    by_id = {cand.candidate_id: cand for cand in c.archive.iter_records(ActionCandidate)}
    priority = c.controller.canonical_priority_ids(pending, by_id)
    calibration = {cid for cid in pending if by_id[cid].config_delta.get("kind") == "ph_calibration_L"}
    assert len(calibration) == 6 and calibration <= set(priority)
    outstanding = c.controller.calibration_outstanding()
    assert len(outstanding) == 6
    e2e.run_repeats(c)
    assert c.controller.calibration_outstanding() == []
    before = blinding.planning_signature(c.controller.ledger.read())
    assert c.controller.maintain()["ph_tau"]["receipt"]["status"] == "written"
    assert blinding.planning_signature(c.controller.ledger.read()) != before  # receipt ends a planning backoff
    # The controller's ready-L dispatch, stop exit and the POST drain use the same hooks.
    from trex.execution import cutoff
    loop = inspect.getsource(main._TrancheLoop)
    assert "canonical_priority_ids(self.pending" in loop and "cutoff.drained(tranches" in loop
    assert "calibration_outstanding(state)" in inspect.getsource(cutoff.drained)
    drain = inspect.getsource(campaign_entry.drain)
    assert drain.index("adapter.service_ph_tau()") < drain.index("adapter.queue_evaluations(pending)")
    assert "tau_signature(state)" in inspect.getsource(main._tranche_planning_signature)


def test_v2_ledger_event_log_feeds_the_freeze_derivation(tmp_path, monkeypatch):
    """Ledger storage keeps events in the append-only log; the blinding event cross-check reads that log."""
    from trex.proton.blinding import _event_exposures
    c = e2e.Campaign(tmp_path, monkeypatch, proton_extra={"prospective_tau_blinding": False})
    parent = e2e.admit_parent(c)
    e2e.run_block(c, parent)
    state = c.controller.ledger.read()
    assert "events" not in state and state["storage"]["version"] == 2
    events = T.committed_events(c.root, state)
    assert events == c.controller.ledger.events()
    found = _event_exposures(state, state["revision"] + 1, events)
    assert len([e for e in found if e["reason"] == "event:lambda_positive_L_complete_while_visible"]) == 6
    assert _event_exposures(state, state["revision"] + 1, []) == []  # explicitly empty event history
