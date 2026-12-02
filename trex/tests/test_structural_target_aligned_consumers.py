"""Consumers of Complexa finals judged by Complexa's own AF2 check (final SU, SU repeat, counts, export)."""
import json
from types import SimpleNamespace

import pytest

from trex.schemas import to_jsonable
from trex.tests.fixtures.structural_target_aligned import complexa_record, controller
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


def _inline_run(tmp_path, monkeypatch):
    built, candidate, pdb, _ = controller(tmp_path, monkeypatch, family="complexa_beam", candidate_id="cx",
                                          intent_contract={"execution_parent_ref": None})
    row = built.annotate_result(complexa_record(candidate, "r1", pdb), candidate, None)
    built.archive.append(row)
    built.observe_generation(candidate, cumulative_gpu_h=0.01, final=True)
    (tmp_path / "target_constraint.json").write_text(json.dumps(to_jsonable(built.target)))
    return built, candidate, row


def test_final_su_clusters_inline_rows_with_their_verified_binder_chain(tmp_path, monkeypatch):
    from trex import final_su
    from trex.foldseek_clusterer import _record_binder_chain
    built, candidate, row = _inline_run(tmp_path, monkeypatch)
    seen = {}

    def cluster(results, *, only_result_ids, **_):
        by_id = {r.result_id: r for r in results}
        seen.update({rid: _record_binder_chain(by_id[rid]) for rid in only_result_ids})
        return SimpleNamespace(status="ok", n_structures=len(only_result_ids),
                               cluster_by_result_id={rid: "c0" for rid in only_result_ids})
    out = final_su.compute(tmp_path, foldseek_binary="foldseek", cluster=cluster)
    assert seen == {"r1": "B"}  # full chain coverage: no empty (excluded) binder chain
    assert out["strict_canonical_L_rows"] == 1
    assert out["strict_rows_by_source"] == {"complexa_inline": 1, "canonical_L": 0}
    assert out["observation_profile"] == "canonical_af2_structural_target_aligned"
    assert all(row["coverage"] == 1.0 for row in out["by_tm"].values())
    assert "Complexa's own" in out["scope"]["numerator"] and "Complexa's own" in out["definition"]


def test_su_repeat_resolves_a_complexa_inline_anchor(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime, su_repeat
    built, candidate, row = _inline_run(tmp_path, monkeypatch)
    state = built.ledger.read()
    batch = state["batches"]["cx"]
    batch.update(approved_candidate=to_jsonable(candidate), dispatch_token="token",
                 approved_launch={"candidate_id": "cx", "launch_id": "launch:cx"})
    monkeypatch.setattr(campaign_runtime, "capabilities", lambda adapter: {
        "complexa_beam": {"executable": True, "requires_parent_pdb": False, "native_setup": {}}})
    monkeypatch.setattr(campaign_runtime, "validate_parent", lambda adapter, generator: None)
    monkeypatch.setattr(su_repeat, "native_parameters", lambda cap, delta, family: None)
    (obligation,) = state["obligations"].values()
    generator, oid = su_repeat._origin(built, state, SimpleNamespace(su_anchor_result_id="r1"))
    assert generator.candidate_id == "cx" and oid == obligation["obligation_id"]
    # A row that is not a strict inline measurement is no anchor.
    built._su_repeat_rows = {}
    stale = {**state, "obligations": {oid: {**obligation, "receipt_ref": {**obligation["receipt_ref"],
                                                                           "row_sha256": "0" * 64},
                                            "source_ref": {**obligation["source_ref"], "row_sha256": "0" * 64}}}}
    for final in stale["batches"]["cx"]["final_rows"]:
        final["source_ref"] = stale["obligations"][oid]["source_ref"]
    assert su_repeat._origin(built, stale, SimpleNamespace(su_anchor_result_id="r1")) is None


def test_family_comparison_counts_inline_evaluated_designs():
    from trex.evidence.family_comparison import compare
    rows = compare({"complexa_beam": {"native_gpu_h": 1.0, "canonical_evaluation_gpu_h": 0.0,
                                                "canonical_L_evaluated": 0, "inline_evaluated": 5,
                                                "strict_rows": 2, "owned_su": 1},
                              "bindcraft2": {"native_gpu_h": 1.0, "canonical_evaluation_gpu_h": 0.5,
                                             "canonical_L_evaluated": 4, "strict_rows": 1, "owned_su": 1}})
    assert rows["families"]["complexa_beam"]["evaluated"] == 5
    assert rows["families"]["bindcraft2"]["evaluated"] == 4


def test_route_ledger_counts_inline_rows_without_canonical_L(tmp_path, monkeypatch):
    from trex.evidence import route_ledger
    from trex.evidence.attribution import is_canonical_su_record, is_complexa_inline_record
    built, candidate, row = _inline_run(tmp_path, monkeypatch)
    assert is_complexa_inline_record(row) and is_canonical_su_record(row)
    data = route_ledger.build([row], {row.result_id: candidate}, {candidate.candidate_id: candidate}, {})
    family = data["family_route_accounting"]["complexa_beam"]
    assert family["inline_evaluated"] == 1 and family["canonical_L_evaluated"] == 0


def test_export_includes_inline_rows_with_their_launch_pinned_settings(tmp_path, monkeypatch):
    from trex.export_best_n import export_best_n
    built, candidate, row = _inline_run(tmp_path, monkeypatch)
    diagnostics = export_best_n(built.archive, target_id=built.target.target_id, out_dir=tmp_path / "export",
                                annotate_dedup=False, copy_pdbs=False)
    assert diagnostics["n_exported"] == 1
    (design,) = json.loads((tmp_path / "export" / "manifest.json").read_text())["designs"]
    assert design["result_id"] == "r1" and design["generating_family"] == "complexa_beam"
    assert design["scoring_protocol_status"] == "complexa_inline_launch_pinned"
    assert design["scoring_protocol_id"] == "complexa_af2folding_inline"
    assert design["scoring_protocol_sha256"] == row.bins["scoring_protocol_sha256"]
    assert design["binder_chain"] == "B" and design["output_chain_identity"] == "verified"


def test_reporting_outcomes_label_inline_obligations(tmp_path, monkeypatch):
    from trex.reporting.outcomes import execution_outcomes
    built, candidate, row = _inline_run(tmp_path, monkeypatch)
    out = execution_outcomes(built.archive.root)
    (batch,) = [b for b in out["batches"] if b["candidate_id"] == "cx"]
    (observation,) = batch["observations"]
    assert observation["evaluation_source"] == "complexa_inline"
    assert observation["result_join"] == "hash_verified"
    assert observation["metrics"]["pLDDT"] == pytest.approx(93.)


def test_structural_contract_states_the_complexa_inline_rule(target_campaign, monkeypatch):
    from trex import campaign_contract
    from trex.evaluation_policy import resolve
    target_campaign(goals=[])
    monkeypatch.setenv("TREX_CANONICAL_OBSERVATION_PROFILE", "canonical_af2_structural_target_aligned")
    policy = resolve("canonical_af2_structural_target_aligned")
    spec = campaign_contract.specification(policy=policy)
    assert spec["success_hierarchy"]["default_structural_success"] == \
        "canonical_primary_L_strict_or_complexa_inline_strict"
    text = campaign_contract.system_prompt("planner", campaign_context={
        "evaluation_state": {"evaluation_tranche_size": 8}, "resolved_evaluation_policy": policy.document()})
    text = " ".join(text.split())
    assert "Complexa designs are judged by Complexa's own" in text
    assert "at most one axis beyond its near-pass margin, by at most 10 margins" in text
    binder = resolve("canonical_af2_binder_aligned")
    assert campaign_contract.specification(policy=binder)["success_hierarchy"][
        "default_structural_success"] == "canonical_primary_L_strict"
