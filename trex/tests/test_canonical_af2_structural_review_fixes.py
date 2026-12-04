"""Complexa inline judgement and the drawn AF2 model, end to end under ``canonical_af2_structural``.

* the Supervisor approval path (``apply_actions``) marks a Complexa launch inline: no canonical L
  is reserved or queued, its obligations close, and an SU repeat resolves its founder;
* the packed Planner/Supervisor request never names the drawn model;
* a Complexa final is its molecule's canonical primary only once, and a final without a
  complete own AF2 check is recorded as not evaluated;
* a Proton paired arm's L, its calibration repeats and their verification use the parent's L model;
* other profiles keep the launch-selected Complexa reward model and the historical profile.
"""
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trex.af2_models import MULTIMER_MODELS, REWARD_MODEL_OVERRIDE
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_DEFAULT_PROFILE as NEW
from trex.identity import RecordRef, digest
from trex.schemas import to_jsonable
from trex.tests.fixtures.canonical_af2_structural import complexa_record, controller

DRAWN = "model_3_multimer_v3"  # a non-default model named by a Complexa row below


# --------------------------------------------------------------------------- approval path

def _structural_context(built, tmp_path, monkeypatch):
    """The structural target context of the ``campaign`` fixture, for this controller's target."""
    from Bio.SeqUtils import seq1
    from trex.output_identity import chain_sequences
    sequence = seq1("".join(next(iter(chain_sequences(built.target_pdb).values()))))
    context = {"schema": "trex.target-context",
               "target": {"sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                          "residue_start": min(i["canonical"] for i in built.target_profile["residue_mapping"])},
               "sources": {}, "claims": [],
               "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}, "secondary_goals": []}}
    path = tmp_path / "structural_target_context.json"
    path.write_text(json.dumps(context))
    monkeypatch.setenv("TREX_TARGET_CONTEXT", str(path))
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("TREX_TARGET_CONTEXT_TARGET_ID", built.target.target_id)


@pytest.fixture
def approved(tmp_path, monkeypatch):
    """A Complexa launch approved through ``apply_actions`` (the Supervisor's continue)."""
    from trex.decision_rule_profiles import a5x_decision_rules
    from trex.execution import campaign_runtime as runtime
    from trex.execution import control_actions as ca
    from trex.tests.fixtures.campaign_control import action, card as campaign_card, launch
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    from trex.tests.fixtures.tranche_controller import add_final
    built, g, pdb, _ = controller(tmp_path, monkeypatch)
    _structural_context(built, tmp_path, monkeypatch)
    built.ledger.charge_generation("g", cumulative_gpu_h=0, final=True, full_launch_evaluation=a5x_decision_rules())
    add_final((built, g, pdb))
    bound = {"kind": "qualified_exact_parameter_bound", "parameter": "num_sequences", "default": 2}
    common = {"executable": True, "operator_id": "fixture", "lane_id": "fixture", "resource_class": "low",
              "runtime_bucket_id": "fixture", "output_bound_semantics": bound,
              "native_parameters": {"num_sequences": {"type": "integer", "minimum": 1, "maximum": 100}}}
    caps = {"proteinmpnn_redesign": {**common, "requires_parent_pdb": True},
            "complexa_beam": {**common, "requires_parent_pdb": False, "native_setup": {}}}
    monkeypatch.setattr(runtime, "capabilities", lambda adapter: caps)
    built.config["campaign"] = {"observation_protocols": {NEW: {"kind": "af2_refold", "qualified": True,
                                                               "executable": True, "status": "qualified"}}}
    evidence = replace(_empty_evidence(), target_id=built.target.target_id, tick_id="campaign_tick")
    evidence = replace(evidence, task_context=runtime.project(built, evidence, slots=2))
    from trex import campaign_contract
    from trex.planner import _materialize_cards, _validate_schema
    card = {**campaign_card(evidence),
            "proposals": [{"method_family": "complexa_beam", "config_delta": {"num_sequences": 2},
                           "execution_parent_ref": None}],
            "requested_observations": [{"request_id": "q1", "kind": "af2_refold", "protocol_id": NEW,
                                        "input_role": "generated_descendants"}]}
    obj = {"abstain": False, "confidence": .4, "cards": [card], "rationale": "observe uncertainty"}
    assert _validate_schema(obj, allowed_evidence_refs={"evidence"}) == (True, "")
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    candidates, rejections = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert not rejections, rejections
    cx = replace(candidates[0], candidate_id="cx_approved")
    built.archive.append(cx)
    result = ca.apply_actions(built, evidence.task_context, [action(evidence, cx)], [cx],
                              decision_id="approve-cx", selected_launches=[launch(cx)])
    assert list(result) == ["cx_approved"], result.rejected
    return built, cx, pdb, evidence


def _complexa_final(built, cx, pdb, rid, **kw):
    row = built.annotate_result(complexa_record(cx, rid, pdb, **kw), cx, None)
    built.archive.append(row)
    return row


def test_an_approved_complexa_launch_is_inline_and_reserves_no_L(approved):
    from trex.execution.tranches import _reserved
    from trex import supervisor
    built, cx, pdb, evidence = approved
    state = built.ledger.read()
    batch = state["batches"]["cx_approved"]
    assert batch["evaluation_source"] == "complexa_inline"
    (first,) = [state["rounds"][rid] for rid in batch["round_ids"]]
    assert first["attempt_reserve_gpu_h"] == 0.
    l_reserved = sum(r.get("attempt_reserve_gpu_h", state["L_cap_gpu_h"]) * r["quota"]
                     for rid, r in state["rounds"].items() if r["batch_id"] == "cx_approved")
    assert l_reserved == 0. and _reserved(state) >= batch["cap_gpu_h"]
    # The Supervisor's generation ceiling does not subtract an L reservation for it.
    options = evidence.task_context["decision_focus"]["affordable_options"]
    assert options["complexa_inline_evaluation_reservation_gpu_h"] == 0.
    remaining = evidence.task_context["decision_focus"]["resources"]
    remaining = remaining.get("remaining_unreserved_GPU_h", remaining.get("remaining_gpu_h"))
    assert supervisor._generation_headroom(cx, evidence) == pytest.approx(remaining)
    from trex.decision_context import core_view
    body = json.loads(supervisor.build_user_prompt(evidence, [], []))
    core = core_view(body["task_context"], supervisor=True)
    assert core["decision_focus"]["affordable_options"]["complexa_inline_evaluation_reservation_gpu_h"] == 0.


def test_approved_inline_finals_close_without_L_and_anchor_an_su_repeat(approved, monkeypatch):
    from trex.execution import campaign_runtime, su_repeat
    built, cx, pdb, _ = approved
    built.ledger.dispatch_generation("cx_approved", token="token")
    row = _complexa_final(built, cx, pdb, "r_cx")
    built.observe_generation(cx, cumulative_gpu_h=0.01, final=True)
    state = built.ledger.read()
    batch = state["batches"]["cx_approved"]
    (obligation,) = [state["obligations"][oid] for oid in batch["observation_ids"]]
    assert obligation["status"] == "complete" and obligation["evaluation_source"] == "complexa_inline"
    assert obligation["receipt_ref"] == obligation["source_ref"] and obligation["canonical_primary"]
    assert not any(c.candidate_id.startswith("tranche_L_") and c.config_delta["tranche_obligation_id"]
                   == obligation["obligation_id"] for c in built.evaluation_candidates())
    assert built.ledger._batch_summary(state, "cx_approved")["evidence_ready"]
    monkeypatch.setattr(campaign_runtime, "validate_parent", lambda adapter, generator: None)
    generator, oid = su_repeat._origin(built, state, SimpleNamespace(su_anchor_result_id=row.result_id))
    assert generator.candidate_id == "cx_approved" and oid == obligation["obligation_id"]


def test_a_non_inline_launch_refuses_a_final_judged_by_complexa(tmp_path, monkeypatch):
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch)  # fake generator: canonical L
    row = built._row(complexa_record(candidate, "r", pdb), 0)
    row["inline_evaluation_status"] = "complete"
    with pytest.raises(ValueError, match="inline-evaluated launch"):
        built.ledger.offer("g", rows=[row])


# --------------------------------------------------------------------------- no model for the LLMs

def test_the_packed_request_never_names_the_drawn_model(approved, monkeypatch):
    from unittest.mock import MagicMock
    from trex import supervisor
    from trex.backends.complexa import canonical_af2_overrides
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.role_dialogue import reply
    built, cx, pdb, evidence = approved
    launch = {"native_overrides": [*canonical_af2_overrides(MULTIMER_MODELS.index(DRAWN)), "++run_name=x", "++seed=3"],
              "progress_protocol_id": "f" * 64, "effective_config": {"num_sequences": 2}}
    row = _complexa_final(built, cx, pdb, "r_cx", bins={
        "effective_launch_config": json.dumps(launch, sort_keys=True), "af2_model_name": DRAWN,
        "af2_model_source": "receipt", "af2_model_requested": "model_2_multimer_v3", "af2_model_mismatch": "1"})
    assert row.bins["af2_model_name"] == DRAWN  # recorded for people (final_su.json)
    built.observe_generation(cx, cumulative_gpu_h=0.01, final=True)
    evidence = replace(evidence, task_context=runtime.project(built, replace(evidence, task_context={}), slots=2))
    ref = next(r["ref"] for r in evidence.task_context["input_rows"] if r["ref"]["local_id"] == "r_cx")
    client = MagicMock()
    final = {"abstain": True, "confidence": .7, "mode_mixture": {"exploit": 0, "rescue": 0, "explore": 1},
             "candidate_decisions": [], "actions": [], "rationale": "fixture"}
    client.chat.side_effect = [reply(final)]
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    out = supervisor.call_supervisor(evidence, [], [])
    assert out.valid and client.chat.call_count == 1
    sent = [call.args[0][-1]["content"] for call in client.chat.call_args_list]
    sent_row = next(row for row in json.loads(sent[0])["task_context"]["input_rows"] if row["ref"] == ref)
    for text in sent:
        assert DRAWN not in text and "model_2_multimer_v3" not in text
        assert "model_nums" not in text and "af2_model" not in text
    assert "effective_launch_config" not in (sent_row.get("bins") or {})


def test_route_rows_of_one_setup_do_not_split_by_drawn_model(monkeypatch):
    from trex.backends.complexa import canonical_af2_overrides
    from trex.evidence.route_ledger import _effective_configuration
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")

    def row(k):
        value = {"native_overrides": [*canonical_af2_overrides(k), "++run_name=r", "++seed=1"],
                 "progress_protocol_id": str(k), "effective_config": {}}
        return SimpleNamespace(bins={"effective_launch_config": json.dumps(value)})
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    assert len({json.dumps(_effective_configuration(row(k)), sort_keys=True) for k in range(5)}) == 1
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)
    assert REWARD_MODEL_OVERRIDE + "0" in _effective_configuration(row(0))["native_overrides"]  # unchanged


# --------------------------------------------------------------------------- primacy and failed checks

def test_one_inline_final_per_molecule_is_primary_and_earns_su(tmp_path, monkeypatch):
    from trex.evidence.attribution import is_canonical_su_record
    from trex.tests.fixtures.tranche_controller import write_pdb
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")
    first = built.annotate_result(complexa_record(candidate, "r1", pdb), candidate, None)
    built.archive.append(first)
    same = tmp_path / "same_sequence.pdb"
    write_pdb(same, shift=1)  # same binder sequence, another pose; annotated before either is admitted
    second = built.annotate_result(complexa_record(candidate, "r2", same, bins={"final_emission_ordinal": "1"}),
                                   candidate, None)
    built.archive.append(second)
    assert first.bins["canonical_primary"] == "true" and second.bins["canonical_primary"] == "false"
    assert is_canonical_su_record(first) and not is_canonical_su_record(second)
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    state = built.ledger.read()
    by_source = {o["source_ref"]["local_id"]: o for o in state["obligations"].values()}
    assert by_source["r1"]["canonical_primary"] and not by_source["r2"]["canonical_primary"]


def test_a_final_without_a_complete_own_check_is_not_evaluated(tmp_path, monkeypatch):
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")
    row = built.annotate_result(complexa_record(candidate, "r1", pdb, metrics={"pLDDT": 93., "iPAE": .1}),
                                candidate, None)
    built.archive.append(row)
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    state = built.ledger.read()
    (obligation,) = state["obligations"].values()
    assert obligation["inline_evaluation_status"] == "failed" and not obligation["canonical_primary"]
    assert obligation["molecule_key"] not in state["claims"]
    summary = built.ledger._batch_summary(state, "cx")
    assert summary["inline_evaluated"] == 0 and summary["inline_not_evaluated"] == 1
    assert summary["valid_canonical_evaluation_complete"] == 0 and not summary["evidence_ready"]
    assert {r["selection"] for r in state["batches"]["cx"]["final_rows"]} == {"inline_not_evaluated"}
    assert built.evaluation_candidates() == []


def test_a_complexa_inline_design_is_not_a_proton_parent(tmp_path, monkeypatch):
    from trex.proton.registry import CampaignView, campaign_parent_entries
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx")
    built.archive.append(built.annotate_result(complexa_record(candidate, "r1", pdb), candidate, None))
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    (entry,) = campaign_parent_entries(CampaignView.from_adapter(built))
    assert entry["status"] == "complexa_inline_not_parent" and entry["admission"] is None
    assert entry["details"] == ["complexa_inline_evaluation_has_no_canonical_L"]


# --------------------------------------------------------------------------- receipts

def _receipt(directory, scored, pdb, **changes):
    from trex.af2_protocol import refilter_protocol
    directory.mkdir(parents=True, exist_ok=True)
    value = {"candidate_id": "cand", "pdb_path": str(scored), "timestamp": 2.,
             "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(), "launch_protocol_id": "launch",
             "backprop": False, "use_initial_atom_pos": False,
             "actual": refilter_protocol("af2_refold", model_names=[DRAWN], num_recycles=3, use_initial_guess=True),
             **changes}
    (directory / (hashlib.sha256(str(scored).encode()).hexdigest() + ".json")).write_text(json.dumps(value))


@pytest.mark.parametrize("change", [{"launch_protocol_id": "other"}, {"backprop": True},
                                    {"use_initial_atom_pos": True}, {"timestamp": -50.}, {"num_recycles": 1},
                                    {"use_initial_guess": False}])
def test_an_inline_receipt_must_record_the_launch_pinned_settings(tmp_path, monkeypatch, change):
    from trex.af2_protocol import annotate_native_result, refilter_protocol
    from trex.tests.test_af2_model_draw import _inline_row
    record, slot = _inline_row(tmp_path, monkeypatch, None)
    pdb = tmp_path / "out" / "s0.pdb"
    directory = slot.proc._trex_progress_path.parent / "af2_protocol_receipts"
    settings = {k: v for k, v in change.items() if k in ("num_recycles", "use_initial_guess")}
    other = {k: v for k, v in change.items() if k not in settings}
    actual = {"actual": refilter_protocol("af2_refold", model_names=[DRAWN], **{
        "num_recycles": 3, "use_initial_guess": True, **settings})} if settings else {}
    _receipt(directory, tmp_path / "tmp" / "t.pdb", pdb, **other, **actual)
    row = annotate_native_result(slot, record, campaign_seed=2)
    assert row.bins["af2_model_source"] == "requested" and row.bins["af2_model_receipt_rejected"]
    _receipt(directory, tmp_path / "tmp" / "t2.pdb", pdb, timestamp=3.)  # a complete receipt, written later
    assert annotate_native_result(slot, record, campaign_seed=2).bins["af2_model_source"] == "receipt"


def test_receipt_indexes_of_concurrent_launches_stay_cached(tmp_path, monkeypatch):
    from trex import af2_protocol
    pdb = tmp_path / "s0.pdb"
    pdb.write_text("ATOM\n")
    directories = [tmp_path / f"launch{i}" / "af2_protocol_receipts" for i in range(2)]
    for directory in directories:
        _receipt(directory, tmp_path / "tmp" / "t.pdb", pdb)
    (directories[0] / "list.json").write_text("[1, 2]")  # not a receipt: skipped, not an error
    reads = []
    original = af2_protocol.json.loads
    monkeypatch.setattr(af2_protocol.json, "loads", lambda text, *a, **k: reads.append(1) or original(text, *a, **k))
    for _ in range(3):
        for directory in directories:
            assert len(af2_protocol._receipt_index(directory)) == 1
    assert len(reads) == 3  # each launch read once while the two alternate


def test_a_receipt_that_could_not_be_read_is_read_again(tmp_path, monkeypatch):
    from pathlib import Path
    from trex import af2_protocol
    pdb = tmp_path / "s0.pdb"
    pdb.write_text("ATOM\n")
    directory = tmp_path / "launch" / "af2_protocol_receipts"
    _receipt(directory, tmp_path / "tmp" / "t.pdb", pdb)
    original, failed = Path.read_text, []
    def flaky(self, *args, **kwargs):  # one transient read error (e.g. a stale NFS handle)
        if not failed:
            failed.append(self)
            raise OSError(116, "Stale file handle")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", flaky)
    assert af2_protocol._receipt_index(directory) == {}
    assert len(af2_protocol._receipt_index(directory)) == 1


# --------------------------------------------------------------------------- Proton model

def _paired_state(built):
    parent_ref = RecordRef(built.origin, "result", "parent", digest("parent")).to_dict()
    return {"obligations": {"p": {"batch_id": "root", "source_ref": parent_ref, "canonical_primary": True},
                            "arm": {"batch_id": "block", "source_ref": {"local_id": "arm"}, "canonical_primary": True},
                            "orphan": {"batch_id": "imported", "source_ref": {"local_id": "o"}}},
            "batches": {"root": {}, "block": {"admission_mode": "paired_block",
                                              "paired_contract": {"origin_parent_key": digest(parent_ref)}},
                        "imported": {"admission_mode": "paired_block",
                                     "paired_contract": {"origin_parent_key": digest("not a campaign row")}}}}


def test_a_paired_arm_L_uses_its_parents_L_model(tmp_path, monkeypatch):
    built, _, _, _ = controller(tmp_path, monkeypatch)
    state = _paired_state(built)
    assert built.l_model("p", state) == built.canonical_model("p")
    assert built.l_model("arm", state) == built.canonical_model("p")
    assert built.l_model("orphan", state) == "model_1_multimer_v3"  # imported parent: measured on model_1
    assert built.l_report_expectation("arm", state) == {"expected_seed": built.canonical_seed("arm"),
                                                        "expected_model": built.canonical_model("p")}
    (tmp_path / "binder").mkdir()
    binder, _, _, _ = controller(tmp_path / "binder", monkeypatch, STRUCTURAL_BINDER_PROFILE, seed_entry=False)
    assert binder.l_model("arm", state) == "model_1_multimer_v3" and binder.l_report_expectation("arm") == {}


def test_the_L_launch_runs_the_controller_set_model(tmp_path, monkeypatch):
    from pathlib import Path
    from trex.backends.af2 import _canonical_model, prepare_af2_refilter_launch
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", NEW)
    monkeypatch.setenv("TREX_AF2_PROTOCOL", "af2_refold")
    pdb = tmp_path / "in.pdb"
    pdb.write_text("ATOM\n")
    cid = "tranche_L_" + "ab" * 32 + "_a1"
    own = _canonical_model(NEW, cid, 7)
    parent = next(m for m in MULTIMER_MODELS if m != own)

    def argv(delta):
        launch = prepare_af2_refilter_launch(
            output_dir=tmp_path / "out", parent_pdb=pdb, target_chain="A", binder_chain="B", gpu_id="0",
            python=Path("/bin/python"), community_root=tmp_path, af2_data_dir=tmp_path, trex_repo_root=tmp_path,
            candidate_id=cid, campaign_seed=7, config_delta=delta)
        return launch.argv[launch.argv.index("--model-names") + 1]
    assert argv({}) == own and argv({"af2_model": parent}) == parent
    with pytest.raises(ValueError, match="five AF2-Multimer"):
        argv({"af2_model": "model_1_ptm"})


def test_a_calibration_repeat_runs_and_is_checked_on_its_members_model(tmp_path):
    from trex.observations.backends import _frozen_model
    from trex.af2_protocol import effective_refilter_protocol
    assert _frozen_model({}) is None and _frozen_model({"af2_model": DRAWN}) == DRAWN
    with pytest.raises(ValueError, match="AF2-Multimer"):
        _frozen_model({"af2_model": "model_9"})
    assert effective_refilter_protocol("af2_refold", {"model_names": DRAWN})["model_names"] == [DRAWN]


# --------------------------------------------------------------------------- other profiles unchanged

def test_other_profiles_keep_the_launch_selected_reward_model(monkeypatch):
    from pathlib import Path
    from trex.backends.complexa import build_complexa_overrides
    from trex.methods import official_defaults as od
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", STRUCTURAL_BINDER_PROFILE)

    def beam(delta):
        return build_complexa_overrides(config_delta=delta, family="complexa_beam", candidate_id="c", target_id="T",
                                        run_name="r", repo=Path("/opt/complexa"), campaign_seed=4)
    assert REWARD_MODEL_OVERRIDE + "0" in beam({})
    pool = beam({"reward_af2_model_nums": "0,1,2,3,4"})
    assert REWARD_MODEL_OVERRIDE + "[0,1,2,3,4]" in pool
    assert "++generation.reward_model.reward_models.af2folding._convert_=all" in pool
    with pytest.raises(ValueError, match="reward_af2_model_nums must be one of"):
        beam({"reward_af2_model_nums": "1"})
    row = od.parameters("complexa_beam")["reward_af2_model_nums"]
    assert (row["initial"], row["official"]) == ("0", "0,1,2,3,4")
    assert od.fixed_by_trex("complexa_beam") == {}
    assert od.parameters("complexa_beam", observation_profile=NEW).get("reward_af2_model_nums") is None
    assert any("official" in p for p in od.containment_problems(
        "complexa_beam", {"nsamples": {"type": "integer", "minimum": 1, "maximum": 8}}))


def test_a_reader_without_a_configured_profile_takes_the_binder_aligned_profile(monkeypatch):
    from trex import final_su
    from trex.structural_progress import label_conflict
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    monkeypatch.delenv("TREX_CANONICAL_OBSERVATION_PROFILE", raising=False)
    assert final_su._historical_profile() == STRUCTURAL_BINDER_PROFILE
    bins = {"observation_profile": STRUCTURAL_BINDER_PROFILE, "evaluation_status": "complete",
            "canonical_primary": "true", "canonical_evaluation_class": "valid_nonstrict"}
    assert label_conflict(bins, {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.}) == "label_value_conflict"
