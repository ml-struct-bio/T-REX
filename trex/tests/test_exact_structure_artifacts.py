"""Explicit structure identity survives selection, export and missing files."""
import json
from dataclasses import replace

import pytest

from trex import controller
from trex.archive import Archive
from trex.evidence_reducer import _has_usable_parent_artifact
from trex.export_best_n import _structure_source, export_best_n
from trex.foldseek_clusterer import _pdb_for_result
from trex.output_identity import structure_file
from trex.panel import _has_structure_artifact
from trex.refilter_consistency_verify import _pdb_for
from trex.schemas import ActionCandidate, to_jsonable
from trex.tick.candidates import _result_has_usable_structure
from trex.tests.fixtures.export_best_n import CAMPAIGN_PROFILE, _mk_pdb, _rec


@pytest.mark.parametrize("state", ["present", "missing", "directory", "folder_only"])
def test_consumers_resolve_only_the_recorded_structure(tmp_path, state):
    directory = tmp_path / "structures"
    directory.mkdir()
    _mk_pdb(directory / "A.pdb")
    original = directory / "B.pdb"
    if state == "present":
        _mk_pdb(original)
    elif state == "directory":
        original.mkdir()
    row = _rec("B", original)
    if state == "folder_only":
        row = replace(row, artifacts={})
    row = replace(row, artifacts={**row.artifacts, "pdb_dir": str(directory)})
    expected = original if state == "present" else None
    before = to_jsonable(row)
    assert structure_file(row.artifacts) == expected
    assert _pdb_for_result(row) == expected
    assert _structure_source(row) == (str(expected) if expected is not None else "")
    assert _pdb_for(to_jsonable(row)) == (str(expected) if expected is not None else None)
    for reader in (_has_usable_parent_artifact,
                   _has_structure_artifact, _result_has_usable_structure):
        assert reader(row) is (state == "present")
    assert to_jsonable(row) == before


def test_explicit_cif_is_used_without_replacing_a_missing_primary(tmp_path):
    cif = tmp_path / "B.cif"
    cif.write_text("# explicitly recorded structure\n")
    assert structure_file({"cif_path": str(cif)}) == cif
    assert structure_file({"pdb_path": str(tmp_path / "missing.pdb"), "cif_path": str(cif)}) is None


@pytest.mark.parametrize("present", [False, True])
def test_parent_resolution_keeps_the_exact_result_structure(tmp_path, present):
    directory = tmp_path / "structures"
    directory.mkdir()
    _mk_pdb(directory / "A.pdb")
    original = directory / "B.pdb"
    if present:
        _mk_pdb(original)
    row = _rec("B", original)
    row = replace(row, artifacts={**row.artifacts, "pdb_dir": str(directory)})
    archive = Archive(tmp_path / "archive")
    archive.append(row)
    candidate = ActionCandidate(candidate_id="redesign", hypothesis_refs=[],
                                method_family="proteinmpnn_redesign", config_delta={},
                                parent_result_id=row.result_id)
    selected = controller._resolve_parent_artifact(archive, candidate)
    assert selected == ((original, row.result_id) if present else None)


@pytest.mark.usefixtures("structural_campaign_profile")
def test_best_n_excludes_missing_structure_without_losing_recorded_measurements(tmp_path):
    directory = tmp_path / "structures"
    directory.mkdir()
    _mk_pdb(directory / "A.pdb")
    original = directory / "B.pdb"
    row = _rec("B", original, canonical=CAMPAIGN_PROFILE)  # a strict canonical L row whose structure is missing
    row = replace(row, artifacts={**row.artifacts, "pdb_dir": str(directory)})
    archive = Archive(tmp_path / "archive")
    archive.append(row)
    stored = to_jsonable(row)
    out = tmp_path / "export"
    diagnostics = export_best_n(archive, target_id=row.target_id, out_dir=out,
                                annotate_dedup=False, copy_pdbs=False)
    assert diagnostics["n_exported"] == 0
    assert json.loads((out / "manifest.json").read_text())["designs"] == []
    [restored] = archive.iter_records(type(row))
    assert to_jsonable(restored) == stored
    assert restored.metrics == row.metrics and restored.gpu_h == row.gpu_h
