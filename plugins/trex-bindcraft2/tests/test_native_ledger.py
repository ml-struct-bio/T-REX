"""BC2 native ledger: final provenance, emission ordinals, stage-1 attempts, zero-final diagnosis."""
from __future__ import annotations

import json
import os

from test_plugin import case, emit, ineligible_finals, native_ledger, rewrite_cif  # noqa: F401
from trex_bindcraft2 import adapter
from trex_bindcraft2.parser import build_ledger, parse_output


def _trajectories(out, rows, *, unfinished=(), attempted=()):
    folder = out / "1_Trajectories"
    folder.mkdir(parents=True, exist_ok=True)
    header = "trajectory,design,length,bindcraft_version,Timing,hash,terminated,autotuned,settings_core\n"
    lines = [header]
    for index, (design, terminated) in enumerate(rows, start=1):
        recipe = design.rsplit("_", 1)[-1]
        lines.append(f"{index},{design},80,BindCraft 2 v1.0.1,worker=0;start={1000 + index};design=1,"
                     f"{recipe},{terminated},,default\n")
        (folder / design).mkdir(exist_ok=True)
        (folder / design / f"{design}_forced_targeting_target.pdb").write_text("intermediate")
    (folder / "!_Trajectories.csv").write_text("".join(lines))
    for design in unfinished:
        (folder / design).mkdir(exist_ok=True)
    state = {"accepted": 0, "attempted": list(attempted), "trajectories": len(rows) + len(unfinished),
             "rejections": {"candidates_rejected": 0, "candidates_scored": 0, "failed_filters": {},
                            "terminated": {"harden": sum(t == "harden" for _, t in rows)}},
             "autotune": {"accepted": 0, "overrides": {}}}
    (out / ".campaign_state.json").write_text(json.dumps(state))


def test_ranked_duplicate_keeps_accepted_label_and_both_provenances(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    emit(out, design="recipe_candidate2", sequence="A" * 30, outcome="passed")
    emit(out, design="recipe_seq0", sequence="A" * 30, stage="ranked", overrides={"rank": "1"})
    record, = parse_output(out, context)
    assert record.bins["native_stage"] == "refolded"
    assert record.bins["native_outcome"] == "accepted"
    assert {"bindcraft2_source_stage", "bindcraft2_native_outcome"}.isdisjoint(record.bins)
    assert record.bins["bindcraft2_stage_outcomes"] == "ranked:accepted,refolded:passed"
    assert record.bins["bindcraft2_ranked_design"] == "recipe_seq0"
    final, = [e for e in native_ledger(out)["entries"] if e["is_final"]]
    assert final["stage_outcomes"] == {"refolded": "passed", "ranked": "accepted"}
    assert [p["stage"] for p in final["provenance"]] == ["refolded", "ranked"]
    assert final["duplicate_resolution"] == "molecule+pose+protocol"
    assert final["result_id"] == record.result_id and final["pose_sha256"]


def test_ranked_duplicate_with_different_pose_is_not_merged(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    emit(out, design="recipe_candidate2", sequence="A" * 30, outcome="passed")
    emit(out, design="recipe_seq0", sequence="A" * 30, stage="ranked",
         target_sequence=("ALA", "GLY", "SER"))
    # Shift the ranked complex: same molecule, different coordinates.
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    cif = out / "3_Ranked" / "recipe_seq0.cif"
    xs = MMCIF2Dict(str(cif))["_atom_site.Cartn_x"]
    rewrite_cif(cif, updates={"_atom_site.Cartn_x": [f"{float(x) + 0.5:.3f}" for x in xs]})
    record, = parse_output(out, context)
    assert record.bins["native_outcome"] == "passed"
    bad, = ineligible_finals(out)
    assert bad["native_stage"] == "ranked"
    assert bad["eligibility_reason"].startswith("ambiguous_duplicate_pose")


def test_emission_ordinals_follow_refolded_table_order_with_honest_fallback(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    emit(out, design="zeta_candidate1", recipe="zeta", sequence="L" * 30, outcome="passed")
    emit(out, design="alpha_candidate1", recipe="alpha", sequence="A" * 30, outcome="rejected")
    emit(out, design="omega_seq0", recipe="omega", sequence="S" * 30, stage="ranked")
    records = {r.bins["bindcraft2_design"]: r for r in parse_output(out, context)}
    assert records["zeta_candidate1"].bins["final_emission_ordinal"] == "0"
    assert records["alpha_candidate1"].bins["final_emission_ordinal"] == "1"
    assert {r.bins["final_emission_ordinal_source"] for n, r in records.items() if n != "omega_seq0"} == {
        "bindcraft2_refolded_csv_row_order"}
    # The ranked table is re-sorted by rank, so it is not an emission order.
    assert "final_emission_ordinal" not in records["omega_seq0"].bins
    assert records["omega_seq0"].bins["final_emission_ordinal_source"] == "unavailable_content_hash_fallback"


def test_failed_filters_are_native_with_margins_from_resolved_settings(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    (out / "campaign_metadata.json").write_text(json.dumps({
        "settings_digest": "abc", "settings": {"autotune": True, "filters": {
            "i_pTM": {"higher": True, "threshold": 0.7},
            "Binder_RMSD": {"higher": False, "threshold": 3.5},
            "All_Atom_Clashes": {"higher": False, "mandatory": False, "threshold": "Infinity"}}}}))
    emit(out, outcome="rejected")  # i_pTM 0.6 < 0.7
    record, = parse_output(out, context)
    assert record.bins["native_failed_filters"] == "native:i_pTM"
    ledger = native_ledger(out)
    final, = [e for e in ledger["entries"] if e["is_final"]]
    assert final["failed_filters"]["status"] == "native"
    margin, = final["failure_margins"]
    assert margin["filter"] == "i_pTM" and margin["unit"] == "fraction_0_1"
    assert margin["margin"] == pact(0.1) and margin["direction"] == "min_threshold_higher_is_better"
    assert ledger["filter_settings"]["status"] == "native_resolved"
    assert ledger["filter_settings"]["filters"]["Binder_RMSD"]["unit"] == "angstrom"
    assert ledger["autotune"]["status"] == "enabled"


def pact(value):
    import pytest
    return pytest.approx(value)


def test_stage1_trajectories_are_logged_attempts_not_finals(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    _trajectories(out, [("design_l30_aaaa", "harden"), ("design_l30_bbbb", "")],
                  unfinished=("design_l30_cccc",), attempted=("aaaa", "bbbb", "cccc"))
    emit(out, outcome="passed")
    record, = parse_output(out, context)
    entries = native_ledger(out)["entries"]
    trajectories = {e["design"]: e for e in entries if e["native_stage"] == "trajectory"}
    assert {k: v["native_outcome"] for k, v in trajectories.items()} == {
        "design_l30_aaaa": "terminated:harden", "design_l30_bbbb": "completed",
        "design_l30_cccc": "unfinished"}
    assert all(not e["is_final"] and e["eligibility"] == "not_eligible" for e in trajectories.values())
    assert trajectories["design_l30_aaaa"]["forced_targeting_intermediate_present"] is True
    assert trajectories["design_l30_cccc"]["claimed_in_native_state"] is True
    assert record.result_id not in {e["result_id"] for e in trajectories.values()}


def test_zero_finals_with_terminated_and_unfinished_trajectories_is_diagnosed(case):
    """A launch with 9 terminated and 2 unfinished trajectories and 0 candidates is diagnosed."""
    launch, context = case
    out = adapter.build_command(launch).output_dir
    rows = [(f"design_l80_{i:04x}", "screen" if i == 3 else "harden") for i in range(9)]
    _trajectories(out, rows, unfinished=("design_l80_e9f4", "design_l80_64c3"),
                  attempted=[d.rsplit("_", 1)[-1] for d, _ in rows] + ["e9f4", "64c3"])
    assert parse_output(out, context) == []
    summary = native_ledger(out)["summary"]
    assert summary["finals"]["total"] == 0
    assert summary["trajectories"] == {"observed": 11, "completed": 0, "unfinished": 2,
                                       "terminated": {"harden": 8, "screen": 1}}
    assert summary["diagnosis"]["classification"] == "zero_finals_native_rejection_and_unfinished"
    assert summary["native_counters"]["rejections"]["candidates_scored"] == 0
    assert summary["unaccounted_native_artifacts"] == []


def test_orphan_structure_without_table_row_is_reported_as_possible_parser_omission(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    cif, table = emit(out)
    table.unlink()
    assert parse_output(out, context) == []
    summary = native_ledger(out)["summary"]
    assert summary["unaccounted_native_artifacts"] == [str(cif.relative_to(out))]
    assert summary["diagnosis"]["classification"] == "parser_omission_suspected"


def test_read_only_ledger_writes_nothing(case):
    launch, _ = case
    out = adapter.build_command(launch).output_dir
    emit(out, outcome="passed")
    before = sorted((p.relative_to(out), p.stat().st_mtime_ns) for p in out.rglob("*"))
    ledger = build_ledger(out)
    after = sorted((p.relative_to(out), p.stat().st_mtime_ns) for p in out.rglob("*"))
    assert before == after and not (out / "trex_native_ledger.json").exists()
    final, = [e for e in ledger["entries"] if e["is_final"]]
    assert final["eligibility"] == "eligible" and final["result_id"] is None
    assert not os.path.exists(out / "trex_candidates")
