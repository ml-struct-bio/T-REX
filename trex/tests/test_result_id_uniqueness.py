from __future__ import annotations
from unittest.mock import patch

import csv
import hashlib
from pathlib import Path

import pytest

from trex.capability_registry import default_registry
from trex.output_parsers.complexa import parse_complexa_output
from trex.output_parsers.types import ParseError, ParserContext


def _write_complexa_rewards(out_dir: Path, pdb_name: str = "model.pdb") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / pdb_name).write_text(
        "ATOM      1  CA  ALA B   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n"
    )
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "pdb_path",
                "sample_type",
                "af2folding_plddt_log",
                "af2folding_i_pae",
                "af2folding_rmsd",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "pdb_path": str(out_dir / pdb_name),
                "sample_type": "final",
                "af2folding_plddt_log": "0.93",
                "af2folding_i_pae": "0.2",
                "af2folding_rmsd": "1.1",
            }
        )


def _ctx(*, tick_id: str = "", artifact_archive_dir: str = "") -> ParserContext:
    return ParserContext(
        target_id="t1",
        runtime_bucket_id="rb1",
        candidate_id="warmstart_00_complexa_beam",
        parent_ids=["warmstart_00_complexa_beam"],
        method_family="complexa_beam",
        tick_id=tick_id,
        artifact_archive_dir=artifact_archive_dir,
    )


def test_complexa_result_id_is_stable_for_same_launch(tmp_path: Path):
    out_dir = tmp_path / "search_binder_local_pipeline_t1_tick001_warmstart_00"
    _write_complexa_rewards(out_dir)

    rid1 = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0].result_id
    rid2 = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0].result_id

    assert rid1 == rid2


def test_complexa_result_id_separates_repeated_warmstart_across_ticks(tmp_path: Path):
    out_dir = tmp_path / "search_binder_local_pipeline_t1_warmstart_00"
    _write_complexa_rewards(out_dir)

    rid1 = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0].result_id
    rid2 = parse_complexa_output(out_dir, _ctx(tick_id="tick002"))[0].result_id

    assert rid1 != rid2


def test_complexa_result_id_separates_launch_dirs_when_tick_missing(tmp_path: Path):
    out1 = tmp_path / "launch_a"
    out2 = tmp_path / "launch_b"
    _write_complexa_rewards(out1, pdb_name="same_model.pdb")
    _write_complexa_rewards(out2, pdb_name="same_model.pdb")

    rid1 = parse_complexa_output(out1, _ctx())[0].result_id
    rid2 = parse_complexa_output(out2, _ctx())[0].result_id

    assert rid1 != rid2


@pytest.mark.native_library  # Complexa parser's native_af2 contract (af2folding rewards become strict keys)
@patch.dict("os.environ", {'TREX_CANONICAL_OBSERVATION_PROFILE': 'native_af2'})
def test_complexa_parser_emits_canonical_strict_metrics_directly(tmp_path: Path):
    out_dir = tmp_path / "launch_official_gate"
    _write_complexa_rewards(out_dir)

    rec = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0]

    assert rec.metrics["pLDDT"] == 93.0
    assert rec.metrics["iPAE"] == 0.2
    assert rec.metrics["binder_scRMSD"] == 1.1
    assert rec.metrics["complexa_native_pLDDT"] == 93.0
    assert rec.metrics["complexa_native_iPAE"] == 0.2
    assert rec.metrics["complexa_native_binder_scRMSD"] == 1.1
    assert rec.bins["strict_score_source"] == "complexa_af2folding_canonical"


def test_complexa_registry_is_direct_scored_not_diagnostic_only():
    reg = default_registry()
    for fam in ("complexa_beam", "complexa_best_of_n", "complexa_fk_steering", "complexa_mcts"):
        cap = reg.get(fam)
        assert cap is not None
        assert cap.outputs_diagnostic_only is False
    for fam in ("proteinmpnn_redesign",):
        cap = reg.get(fam)
        assert cap is not None
        assert cap.outputs_diagnostic_only is True


def test_complexa_parser_missing_core_metrics_is_diagnostic_fallback(tmp_path: Path):
    out_dir = tmp_path / "cx_missing"
    out_dir.mkdir()
    (out_dir / "candidate.pdb").write_text(
        "ATOM      1  CA  ALA B   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n"
    )
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pdb_path", "pdb_index", "aatype", "total_reward", "sample_type", "metadata_tag"],
        )
        writer.writeheader()
        writer.writerow({
            "pdb_path": str(out_dir / "candidate.pdb"),
            "pdb_index": "0",
            "aatype": "ACDE",
            "total_reward": "0.0",
            "sample_type": "final",
            "metadata_tag": "af2_failed",
        })

    rec = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0]
    assert rec.metrics == {}
    for key in ("pLDDT", "iPAE", "binder_scRMSD"):
        assert key not in rec.metrics
    assert "strict_score_source" not in rec.bins
    assert rec.bins["complexa_af2folding_status"] == "missing_core_metrics"
    assert rec.bins["needs_canonical_score_conversion"] == "1"
    assert rec.artifacts["pdb_path"].endswith("candidate.pdb")


def test_complexa_parser_normalizes_relative_structure_path(tmp_path: Path, structural_campaign_profile):
    out_dir = tmp_path / "cx_relative"
    out_dir.mkdir()
    (out_dir / "candidate.pdb").write_text(
        "ATOM      1  CA  ALA B   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n"
    )
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pdb_path", "sample_type", "af2folding_plddt_log",
                "af2folding_i_pae", "af2folding_rmsd",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "pdb_path": "candidate.pdb",
            "sample_type": "final",
            "af2folding_plddt_log": "0.93",
            "af2folding_i_pae": "0.2",
            "af2folding_rmsd": "1.1",
        })

    rec = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0]
    assert rec.artifacts["pdb_path"] == str((out_dir / "candidate.pdb").resolve())
    # Under the campaign pair a Complexa final carries no strict keys; it awaits canonical AF2.
    assert rec.bins["needs_canonical_score_conversion"] == "1"
    assert "strict_score_source" not in rec.bins


def test_complexa_external_structure_is_archived_and_replayable(tmp_path: Path):
    out_dir = tmp_path / "worker_archive"
    out_dir.mkdir()
    backend_dir = tmp_path / "backend_checkout"
    backend_dir.mkdir()
    durable_dir = tmp_path / "campaign_archive" / "complexa_artifacts"
    source = backend_dir / "candidate.pdb"
    source.write_text("ATOM      1  CA  ALA B   1       0.0   0.0   0.0  1.00 90.00           C\nEND\n")
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pdb_path", "sample_type", "af2folding_plddt_log", "af2folding_i_pae", "af2folding_rmsd"])
        writer.writeheader()
        writer.writerow({"pdb_path": str(source), "sample_type": "final", "af2folding_plddt_log": "0.93", "af2folding_i_pae": "0.2", "af2folding_rmsd": "1.1"})

    context = _ctx(tick_id="tick001", artifact_archive_dir=str(durable_dir))
    first = parse_complexa_output(out_dir, context)[0]
    archived = Path(first.artifacts["pdb_path"])
    assert archived.is_relative_to(durable_dir.resolve())
    assert archived.read_bytes() == source.read_bytes()
    assert first.artifacts["pdb_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert first.artifacts["native_source_pdb_path"] == str(source.resolve())

    source.unlink()
    replay = parse_complexa_output(out_dir, context)[0]
    assert replay.result_id == first.result_id
    assert replay.artifacts["pdb_path"] == str(archived)
    assert replay.metrics == first.metrics


def test_complexa_external_structure_change_does_not_replace_archived_copy(tmp_path: Path):
    out_dir = tmp_path / "worker_archive"
    out_dir.mkdir()
    source = tmp_path / "candidate.pdb"
    source.write_text("ORIGINAL\n")
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pdb_path", "sample_type"])
        writer.writeheader()
        writer.writerow({"pdb_path": str(source), "sample_type": "final"})
    context = _ctx(artifact_archive_dir=str(tmp_path / "campaign_archive" / "complexa_artifacts"))
    archived = Path(parse_complexa_output(out_dir, context)[0].artifacts["pdb_path"])
    source.write_text("CHANGED\n")
    with pytest.raises(ParseError, match="changed after archival"):
        parse_complexa_output(out_dir, context)
    assert archived.read_text() == "ORIGINAL\n"


def test_complexa_missing_core_with_missing_structure_does_not_trigger_chain_noop(tmp_path: Path):
    out_dir = tmp_path / "cx_missing_artifact"
    out_dir.mkdir()
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pdb_path", "sample_type", "metadata_tag"],
        )
        writer.writeheader()
        writer.writerow({
            "pdb_path": "gone.pdb",
            "sample_type": "final",
            "metadata_tag": "af2_failed",
        })

    rec = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0]
    assert rec.metrics == {}
    assert rec.artifacts == {}
    assert rec.bins["complexa_af2folding_status"] == "missing_core_metrics"
    assert rec.bins["score_conversion_status"] == "missing_structure_artifact"
    assert rec.bins["artifact_status"] == "missing_or_unusable_pdb_path"
    assert "needs_canonical_score_conversion" not in rec.bins


def test_complexa_core_metrics_without_structure_do_not_emit_strict_keys(tmp_path: Path):
    out_dir = tmp_path / "cx_core_missing_artifact"
    out_dir.mkdir()
    with (out_dir / "rewards_search_binder_local_pipeline_0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pdb_path", "sample_type", "af2folding_plddt_log",
                "af2folding_i_pae", "af2folding_rmsd",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "pdb_path": "gone.pdb",
            "sample_type": "final",
            "af2folding_plddt_log": "0.96",
            "af2folding_i_pae": "0.1",
            "af2folding_rmsd": "0.7",
        })

    rec = parse_complexa_output(out_dir, _ctx(tick_id="tick001"))[0]
    for key in ("pLDDT", "iPAE", "binder_scRMSD"):
        assert key not in rec.metrics
    assert rec.metrics["complexa_native_pLDDT"] == 96.0
    assert rec.metrics["complexa_native_iPAE"] == 0.1
    assert rec.metrics["complexa_native_binder_scRMSD"] == 0.7
    assert rec.artifacts == {}
    assert "strict_score_source" not in rec.bins
    assert rec.bins["complexa_af2folding_status"] == "missing_structure_artifact"
    assert rec.bins["artifact_status"] == "missing_or_unusable_pdb_path"
