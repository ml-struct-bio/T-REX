"""Unit tests for greedy Pareto panel selection."""

from __future__ import annotations
from unittest.mock import patch

import dataclasses
import json

import pytest

from trex.panel import ProductionPanelConfig, best_near_miss_backups, production_quality, select_production_panel
from trex.archive import Archive
from trex.finalize_panel import (
    FINAL_PANEL_OUTPUT_SCHEMA,
    finalize_panel,
    main as panel_main,
)
from trex.schemas import PanelSelection, ResultRecord


from trex.tests.fixtures.panel import _strict_candidate  # noqa: F401


def test_production_panel_uses_strict_success(tmp_path):
    pdb = tmp_path / "binder.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    a = _strict_candidate("a", str(pdb), fs="FS_a", seq="S_a", p=94.0)
    b = _strict_candidate("b", str(pdb), fs="FS_b", seq="S_b", p=91.0)
    panel = select_production_panel([a, b], cfg=ProductionPanelConfig(K=2))
    assert panel.selected_ids == ["a", "b"]
    assert panel.diversity_bins["structure"] == 2
    assert panel.panel_value > 0


def test_production_panel_hard_gates_missing_structure(tmp_path):
    missing = _strict_candidate(
        "missing", str(tmp_path / "missing.pdb"), fs="FS_a", seq="S_a"
    )
    directory_path = tmp_path / "directory.pdb"
    directory_path.mkdir()
    directory = _strict_candidate(
        "directory", str(directory_path), fs="FS_b", seq="S_b"
    )
    panel = select_production_panel(
        [missing, directory], cfg=ProductionPanelConfig(K=2)
    )
    assert panel.selected_ids == []
    assert any("missing_structure_artifact" in r for r in panel.hard_gate_failures)


def test_production_panel_requires_trusted_foldseek_bin(tmp_path):
    pdb = tmp_path / "binder.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    untrusted = _strict_candidate("untrusted", str(pdb), fs="FS_a", seq="S_a")
    untrusted = dataclasses.replace(untrusted, bins={"strict_sequence_cluster_id": "S_a"})

    panel = select_production_panel([untrusted], cfg=ProductionPanelConfig(K=1))

    assert panel.selected_ids == []
    assert any("missing_trusted_structure_bin" in r for r in panel.hard_gate_failures)


def test_production_panel_prefers_structure_diversity(tmp_path):
    pdb = tmp_path / "binder.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    a = _strict_candidate("a", str(pdb), fs="FS_a", seq="S_a", p=95.0)
    dup = _strict_candidate("dup", str(pdb), fs="FS_a", seq="S_dup", p=99.0)
    b = _strict_candidate("b", str(pdb), fs="FS_b", seq="S_b", p=91.0)
    panel = select_production_panel([a, dup, b], cfg=ProductionPanelConfig(K=2))
    assert set(panel.selected_ids) == {"dup", "b"}


def test_best_near_miss_backups_are_separate_from_panel(tmp_path):
    pdb = tmp_path / "binder.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    near = ResultRecord(
        result_id="near",
        parent_ids=[],
        target_id="t",
        method_family="complexa_beam",
        
        metrics={"pLDDT": 92.0, "iPAE": 0.35, "binder_scRMSD": 1.1},
        
        
        gpu_h=0.2,
        exit_status="ok",
        bins={"foldseek": "NM_a"},
        artifacts={"pdb_path": str(pdb)},
    )
    assert best_near_miss_backups([near], K=1) == ["near"]
    assert production_quality(near) >= 0.0


@pytest.mark.usefixtures("structural_campaign_profile")
def test_finalize_panel_uses_archive_records(tmp_path):
    pdb = tmp_path / "binder.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C\n"
    )
    arc = Archive(tmp_path / "arc")
    arc.append(_strict_candidate("a", str(pdb), fs="FS_a", seq="S_a", p=94.0,
                                 canonical="canonical_af2_binder_aligned"))
    panel, diagnostics = finalize_panel(
        arc,
        target_id="t",
        panel_size=1,
        panel_id="test_panel",
        run_dedup=False,
    )
    assert panel.selected_ids == ["a"]
    assert diagnostics["n_strict"] == 1
    assert diagnostics["settings"]["panel_size"] == 1
    assert diagnostics["settings"]["collapse_tm_score"] == 0.80
    assert diagnostics["settings"]["su_tm_score"] == 0.60


def test_finalize_panel_rejects_invalid_settings(tmp_path):
    archive = Archive(tmp_path / "archive")
    with pytest.raises(ValueError, match="panel_size must be positive"):
        finalize_panel(archive, target_id="t", panel_size=0, run_dedup=False)
    with pytest.raises(ValueError, match="sequence_identity"):
        finalize_panel(
            archive,
            target_id="t",
            run_dedup=False,
            sequence_identity=1.1,
        )


def test_panel_cli_is_read_only_on_missing_archive(tmp_path, capsys):
    missing = tmp_path / "missing"
    return_code = panel_main(
        [
            "--archive-root",
            str(missing),
            "--target-id",
            "t",
        ]
    )

    assert return_code == 2
    assert "not a directory" in capsys.readouterr().err
    assert not missing.exists()


def test_panel_cli_output_is_versioned_and_prevents_duplicate_append(tmp_path, capsys):
    archive_root = tmp_path / "archive"
    Archive(archive_root)
    args = [
        "--archive-root",
        str(archive_root),
        "--target-id",
        "t",
        "--panel-size",
        "4",
        "--panel-id",
        "publication-panel",
        "--no-dedup",
        "--append",
    ]

    assert panel_main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == FINAL_PANEL_OUTPUT_SCHEMA
    assert payload["appended"] is True
    assert payload["diagnostics"]["settings"]["panel_size"] == 4

    assert panel_main(args) == 2
    assert "already exists" in capsys.readouterr().err
    assert len(list(Archive(archive_root).iter_records(PanelSelection))) == 1


def test_production_bins_family_uses_refilter_source_family():
    """Every strict SU sits on a structure_refilter record (only the AF2 refilter
    writes the canonical strict keys), so method_family is always
    'structure_refilter'. production_bins['family'] must instead surface the
    GENERATING family so the family-diversity bin/tie-break is meaningful."""
    from trex.panel import production_bins

    def _refilter_su(rid, src_family):
        return ResultRecord(
            result_id=rid,
            parent_ids=[],
            target_id="t",
            method_family="structure_refilter",
            
            metrics={"pLDDT": 92, "iPAE": 0.17, "binder_scRMSD": 1.1},
            
            
            gpu_h=1.0,
            exit_status="ok",
            bins={"foldseek_su": f"fs_{rid}", "refilter_source_family": src_family},
        )

    a = _refilter_su("r1", "complexa_beam")
    b = _refilter_su("r2", "complexa_mcts")
    assert production_bins(a)["family"] == "complexa_beam"
    assert production_bins(b)["family"] == "complexa_mcts"
    # two different generators -> family-diversity bin counts 2, not 1.
    assert len({production_bins(a)["family"], production_bins(b)["family"]}) == 2


def test_production_bins_family_falls_back_to_method_family():
    """When refilter_source_family is absent (e.g. a native record), fall back to
    method_family."""
    from trex.panel import production_bins

    rec = ResultRecord(
        result_id="r3",
        parent_ids=[],
        target_id="t",
        method_family="complexa_beam",
        
        metrics={"pLDDT": 92, "iPAE": 0.17, "binder_scRMSD": 1.1},
        
        
        gpu_h=1.0,
        exit_status="ok",
        bins={"foldseek_su": "fs_r3"},
    )
    assert production_bins(rec)["family"] == "complexa_beam"
