from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import pytest

from test_plugin import case, emit, ineligible_finals, native_ledger, pdb, rewrite_cif
from trex.output_parsers import ParseError
from trex_bindcraft2 import adapter
from trex_bindcraft2.parser import parse_output


@pytest.fixture
def pair(case, tmp_path, monkeypatch):
    launch, context = case
    mouse = tmp_path / "mouse.pdb"
    mouse.write_text(pdb(sequence=("ALA", "GLY", "ALA")))
    profile = {
        "schema": "trex.bindcraft2.targets.v1", "primary": "human",
        "targets": [
            {"name": "human", "target_id": context.target_id, "pdb": str(launch.target_pdb),
             "chain": "C", "hotspots": ["C20"], "taxon_id": 9606, "weight": 1},
            {"name": "mouse", "target_id": "mouse_test", "pdb": str(mouse),
             "chain": "C", "hotspots": ["C35"], "taxon_id": 10090, "weight": 2},
        ],
        "evaluation_conditions": [
            {"id": "human_acid", "target": "human", "pH": 6.5, "quantity": "binding", "desired": "detected"},
            {"id": "human_neutral", "target": "human", "pH": 7.4, "quantity": "binding", "desired": "not_detected"},
            {"id": "mouse_binding", "target": "mouse", "pH": None, "quantity": "binding", "desired": "detected"},
        ],
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("TREX_BINDCRAFT2_TARGET_PROFILE", str(path))
    return launch, context, profile, path


def emit_pair(out, *, stage="refolded", sequence="L" * 30, overrides=None):
    design = "recipe_candidate1" if stage == "refolded" else "recipe_seq0"
    fields = {"targets": "mouse;human", "target_weights": "2;1", "pLDDT": "0.81;0.92",
              "i_pTM": ";0.6", "i_pAE": "0.3;0.2", "Binder_RMSD": "1.2",
              "Timing": "worker=0;start=12;reprediction=23"}
    fields.update(overrides or {})
    paths = {}
    for name, target in (("human", ("ALA", "GLY", "SER")), ("mouse", ("ALA", "GLY", "ALA"))):
        original, table = emit(out, stage=stage, design=design, target_sequence=target,
                               sequence=sequence, overrides=fields)
        renamed = original.with_name(f"{design}_{name}.cif")
        original.rename(renamed)
        paths[name] = renamed
    # emit wrote twice for the two CIFs; the native table has one joint row.
    lines = table.read_text().splitlines(True)
    table.write_text("".join(lines[:2]))
    return paths, table


def test_two_target_launch_and_pH_is_assay_metadata_only(pair):
    launch, _, profile, _ = pair
    out = adapter.build_command(launch).output_dir
    settings = json.loads((out / "settings.json").read_text())
    manifest = json.loads((out / adapter.MANIFEST).read_text())
    assert manifest["schema"] == "trex.bindcraft2.launch.v2"
    assert [t["name"] for t in settings["targets"]] == ["human", "mouse"]
    assert settings["targets"][1]["hotspots"] == "C35"
    assert settings["forced_targeting"] is True
    assert manifest["forced_targeting"] is True
    assert all(t["objective"] == "target" for t in settings["targets"])
    assert "pH" not in settings and all("pH" not in target for target in settings["targets"])
    assert manifest["target_profile"]["evaluation_conditions"] == profile["evaluation_conditions"]
    assert "design_workers" not in settings and "auto_multi_gpu" not in settings


def test_two_target_record_has_one_id_and_correct_state_evidence(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out)
    record, = parse_output(out, context)
    assert record.target_id == context.target_id
    assert record.bins["binder_sequence"] == "L" * 30
    assert "sequence" not in record.bins
    assert record.metrics["bindcraft2_native_mouse_pLDDT"] == 0.81
    assert record.metrics["bindcraft2_native_human_pLDDT"] == 0.92
    assert "bindcraft2_native_mouse_i_pTM" not in record.metrics
    assert record.metrics["bindcraft2_native_shared_Binder_RMSD"] == 1.2
    assert record.artifacts["pdb_path"] == record.artifacts["human_pdb_path"]
    evidence = json.loads(Path(record.artifacts["condition_evidence_path"]).read_text())
    assert len(evidence["predicted_states"]) == 2
    assert all(s["prediction_pH"] is None for s in evidence["predicted_states"])
    assert all(c["status"] == "unmeasured" for c in evidence["requested_assays"])
    assert evidence["pH_selectivity"] == evidence["cross_species_binding"] == "unmeasured"
    assert evidence["challenge_objective"]["reward"] == pytest.approx(.7)
    assert record.metrics["bindcraft2_native_joint_interface_confidence"] == pytest.approx(.7)
    assert not evidence["challenge_objective"]["pH_reward_enabled"]
    assert not hasattr(record, "panel_ready") and not hasattr(record, 'metrics_calibrated') and record.gpu_h == 0
    assert not {"pLDDT", "iPAE", "binder_scRMSD"} & set(record.metrics)
    assert parse_output(out, context) == [record]


def test_missing_species_metric_is_not_a_joint_reward(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out, overrides={"i_pAE": ";0.2"})
    record, = parse_output(out, context)
    evidence = json.loads(Path(record.artifacts["condition_evidence_path"]).read_text())
    assert evidence["challenge_objective"]["reward"] is None
    assert "bindcraft2_native_joint_interface_confidence" not in record.metrics


@pytest.mark.parametrize("change", ["primary_id", "primary_sites", "duplicate_name", "bad_weight", "bad_chain", "bad_pH", "target_pH", "unknown_condition"])
def test_bad_profiles_rejected_before_output(pair, change):
    launch, _, profile, path = pair
    if change == "primary_id": profile["targets"][0]["target_id"] = "wrong"
    if change == "primary_sites": profile["targets"][0]["hotspots"] = ["C10"]
    if change == "duplicate_name": profile["targets"][1]["name"] = "human"
    if change == "bad_weight": profile["targets"][1]["weight"] = -1
    if change == "bad_chain": profile["targets"][1]["chain"] = "D"
    if change == "bad_pH": profile["evaluation_conditions"][0]["pH"] = True
    if change == "target_pH": profile["targets"][1]["pH"] = 6.5
    if change == "unknown_condition": profile["evaluation_conditions"][0]["target"] = "missing"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        adapter.build_command(launch)
    assert not launch.output_root.exists()


@pytest.mark.parametrize("fields", [{"targets": "human;mouse"}, {"targets": "mouse;unknown"},
                                    {"target_weights": "1;2"}, {"pLDDT": "0.9;0.8;0.7"}])
def test_bad_target_metric_associations_rejected(pair, fields):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out, overrides=fields)
    assert parse_output(out, context) == []
    bad, = ineligible_finals(out)
    assert bad["eligibility"] == "not_eligible" and bad["result_id"] is None


def test_out_of_unit_state_metric_is_dropped_and_flagged(pair):
    """An out-of-unit cell is dropped and named; the final and other cells survive."""
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out, overrides={"i_pAE": "31;0.2"})
    record, = parse_output(out, context)
    assert "native_unit_violation" in record.bins and "i_pAE=31.0" in record.bins["native_unit_violation"]
    assert "bindcraft2_native_joint_interface_confidence" not in record.metrics  # one state lacks iPAE


@pytest.mark.parametrize("stage", ["refolded", "ranked"])
def test_missing_secondary_is_incomplete_not_joint_success(pair, stage):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    paths, _ = emit_pair(out, stage=stage)
    original = paths["mouse"].read_bytes()
    paths["mouse"].unlink()
    assert parse_output(out, context) == []
    paths["mouse"].write_bytes(original)
    assert len(parse_output(out, context)) == 1


def test_target_snapshot_tampering_rejected(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    (out / "input_mouse.pdb").write_text("changed")
    with pytest.raises(ParseError, match="snapshot changed"):
        parse_output(out, context)


def test_identical_binder_required_across_targets(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    paths, _ = emit_pair(out)
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    data = MMCIF2Dict(str(paths["mouse"]))
    residues = ["ALA" if chain == "B" else residue for chain, residue in
                zip(data["_atom_site.auth_asym_id"], data["_atom_site.label_comp_id"])]
    rewrite_cif(paths["mouse"], updates={"_atom_site.label_comp_id": residues})
    assert parse_output(out, context) == []
    bad, = ineligible_finals(out)
    assert bad["eligibility_reason"].startswith("binder_sequence_mismatch")


def test_ranked_and_refolded_deduplicate_one_sequence(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out)
    emit_pair(out, stage="ranked")
    record, = parse_output(out, context)
    assert record.bins["native_stage"] == "refolded"
    assert record.bins["native_outcome"] == "accepted"
    assert {"bindcraft2_source_stage", "bindcraft2_native_outcome"}.isdisjoint(record.bins)


def test_completed_csv_rows_survive_truncated_last_row(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    _, table = emit(out)
    with table.open("a") as stream:
        stream.write("interrupted_candidate2,partial")
    records = parse_output(out, context)
    assert len(records) == 1
    assert records[0].bins["bindcraft2_design"] == "recipe_candidate1"


def test_native_pair_scores_reach_advisory_evidence_only(pair, monkeypatch):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out)
    record, = parse_output(out, context)
    from trex.backend_extensions import clear_backend_adapter_cache
    from trex.evidence_reducer import _record_advisory_scores, build_diagnostic_metric_stats
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_bindcraft2.adapter:create_adapter")
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    clear_backend_adapter_cache()
    try:
        scores = _record_advisory_scores(record)
        assert scores["human_pLDDT"] == 0.92
        assert scores["mouse_pLDDT"] == 0.81
        assert "mouse_i_pTM" not in scores
        assert not {"pLDDT", "iPAE", "binder_scRMSD"} & set(record.metrics)
        summaries = build_diagnostic_metric_stats([record])
        assert summaries["bindcraft2_native_human_pLDDT"].n == 1
        assert summaries["bindcraft2_native_mouse_pLDDT"].median_raw == .81
    finally:
        clear_backend_adapter_cache()


def test_relocated_bundle_replay_preserves_identity(pair, tmp_path):
    import shutil
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out)
    original, = parse_output(out, context)
    replay = tmp_path / "replay"
    shutil.copytree(out, replay, ignore=shutil.ignore_patterns("trex_candidates"))
    copied, = parse_output(replay, context)
    assert copied.result_id == original.result_id
    assert Path(copied.artifacts["pdb_path"]).is_relative_to(replay)


def test_completed_csv_rows_survive_truncated_quoted_field(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    _, table = emit(out)
    with table.open("a") as stream:
        stream.write('interrupted_candidate2,"unfinished\nfield')
    assert len(parse_output(out, context)) == 1


def test_corrupt_committed_csv_is_not_hidden_by_partial_tail(case):
    launch, context = case
    out = adapter.build_command(launch).output_dir
    _, table = emit(out)
    with table.open("a") as stream:
        stream.write('bad,"quoted"junk,invalid\npartial')
    with pytest.raises(ParseError):
        parse_output(out, context)


def test_two_target_native_cost_is_charged_once(pair):
    launch, context, _, _ = pair
    out = adapter.build_command(launch).output_dir
    emit_pair(out)
    from trex.execution.result_processing import WorkerOutputRequest, process_worker_output
    from trex.backend_extensions import clear_backend_adapter_cache
    from unittest.mock import patch
    with patch.dict("os.environ", TREX_BACKEND_PLUGINS="trex_bindcraft2.adapter:create_adapter",
                    TREX_DISABLE_ENTRYPOINT_BACKENDS="1"):
        clear_backend_adapter_cache()
        try:
            request = WorkerOutputRequest(candidate=launch.candidate, requested_output_directory=out,
                target=launch.target, tick_id="tick", target_pdb_path=str(launch.target_pdb),
                target_chains_csv="C", binder_chain="D", elapsed_gpu_hours=0.02,
                runtime_bucket_id=context.runtime_bucket_id)
            result = process_worker_output(request)
            assert result.parser_error is None
            record, = result.result_records
            assert record.gpu_h == pytest.approx(0.02)
            duplicate = process_worker_output(replace(request, elapsed_gpu_hours=0.03,
                previously_archived_gpu_hours=0.02, previously_archived_result_ids=frozenset([record.result_id])))
            assert not duplicate.result_records
            assert duplicate.elapsed_gpu_hours_delta == pytest.approx(0.01)
        finally:
            clear_backend_adapter_cache()
