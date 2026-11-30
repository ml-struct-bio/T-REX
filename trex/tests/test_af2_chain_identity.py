"""Synthetic chain-identity regressions; no model or design backend is run."""
from __future__ import annotations
from unittest.mock import patch

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.af2_chain_identity import resolve_prediction_chains, resolve_target_residue_numbering
from trex.clustering_cache import _cached_sequence_for_result
from trex.foldseek_clusterer import _record_binder_chain, _write_chain_only_pdb
from trex.output_parsers.af2_refilter import parse_af2_refilter_output
from trex.output_parsers.types import ParserContext
from trex.schemas import ResultRecord
from trex.sequence_clusterer import _sequence_for_result
from trex.success_criteria import is_strict_success


def write_pdb(path, chains):
    lines = []
    serial = 0
    for chain, residues in chains.items():
        for pos, residue in enumerate(residues, 1):
            serial += 1
            lines.append(f"ATOM  {serial:5d}  CA  {residue:3s} {chain}{pos:4d}    "
                         f"{float(pos):8.3f}{0.:8.3f}{0.:8.3f}  1.00  0.00           C")
    path.write_text("\n".join(lines) + "\nEND\n")


@pytest.fixture
def pair(tmp_path):
    source = tmp_path / "input.pdb"
    prediction = tmp_path / "af2_refilter_prediction.pdb"
    write_pdb(source, {"A": ["SER", "THR"], "B": ["ALA", "GLY", "ALA"]})
    write_pdb(prediction, {"A": ["ALA", "GLY", "ALA"], "B": ["SER", "THR"]})
    report = {
        "input_pdb": str(source), "binder_chain": "A", "target_chain": "B",
        "metrics": {"plddt": .95, "i_pae": .1, "binder_scrmsd_ca": 1.,
                    "predicted_pdb": str(prediction), "model_names": ["one"]},
    }
    (tmp_path / "af2_refilter_result.json").write_text(json.dumps(report))
    return source, prediction, report


def parse(tmp_path):
    return parse_af2_refilter_output(tmp_path, ParserContext(
        target_id="synthetic", runtime_bucket_id="test", candidate_id="test",
        parent_ids=[], method_family="structure_refilter",
        binder_chain="A", target_chains_csv="B",
    ))[0]


def legacy_record(prediction):
    return ResultRecord(
        result_id="legacy", parent_ids=[], target_id="synthetic",
        method_family="structure_refilter", 
        metrics={"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.},
          gpu_h=.01, exit_status="ok",
        bins={"af2_strict_basis": "canonical", "binder_chain": "A"},
        artifacts={"pdb_path": str(prediction)},
    )


@pytest.mark.native_library  # unaudited AF2 parser path (native_af2): an unrecorded report keeps its raw strict keys
@patch.dict("os.environ", {"TREX_CANONICAL_OBSERVATION_PROFILE": "native_af2",
                           "TREX_AF2_PROTOCOL": "af2_legacy_refold"})
def test_parser_records_prediction_identity_and_preserves_measurements(tmp_path, pair):
    rec = parse(tmp_path)
    assert rec.bins["binder_chain"] == "B"
    assert rec.bins["target_chains"] == "A"
    assert rec.bins["af2_chain_identity"] == "verified"
    assert {"binder_chain", "target_chains"}.isdisjoint(rec.artifacts)
    assert rec.metrics == {"pLDDT": 95., "iPAE": .1, "binder_scRMSD": 1.}
    assert is_strict_success(rec.metrics)


def test_legacy_archive_is_resolved_without_mutation(tmp_path, pair):
    rec = legacy_record(pair[1])
    before = copy.deepcopy(rec)
    original_report = (tmp_path / "af2_refilter_result.json").read_bytes()
    chain = _record_binder_chain(rec)
    assert chain == "B"
    extracted = tmp_path / "binder.pdb"
    assert _write_chain_only_pdb(pair[1], extracted, preferred_chain=chain) == (True, "B")
    assert len([line for line in extracted.read_text().splitlines() if line.startswith("ATOM")]) == 2
    assert _sequence_for_result(rec) == ("ST", "B")
    assert rec == before
    assert (tmp_path / "af2_refilter_result.json").read_bytes() == original_report


def test_verified_record_is_portable_without_original_input_or_report(tmp_path, pair):
    rec = parse(tmp_path)
    pair[0].unlink()
    (tmp_path / "af2_refilter_result.json").unlink()
    assert _record_binder_chain(rec) == "B"
    assert _cached_sequence_for_result(rec, "B") == ("ST", "B")
    # A replaced structure at the same path must not reuse a cached sequence.
    write_pdb(pair[1], {"A": ["ALA", "GLY", "ALA"], "B": ["GLY", "THR"]})
    assert _record_binder_chain(rec) == ""
    assert _cached_sequence_for_result(rec, "B") == (None, None)


@pytest.mark.parametrize("problem", ["missing_input", "missing_report", "malformed_report", "ambiguous_binder", "target_mismatch"])
def test_unresolved_identity_never_falls_back_to_target(tmp_path, pair, problem):
    source, prediction, report = pair
    if problem == "missing_input":
        source.unlink()
    elif problem == "missing_report":
        (tmp_path / "af2_refilter_result.json").unlink()
    elif problem == "malformed_report":
        (tmp_path / "af2_refilter_result.json").write_text("[]")
    elif problem == "ambiguous_binder":
        write_pdb(prediction, {"A": ["SER", "THR"], "B": ["SER", "THR"]})
    else:
        write_pdb(prediction, {"A": ["GLY", "GLY", "ALA"], "B": ["SER", "THR"]})
    rec = legacy_record(prediction)
    assert _record_binder_chain(rec) == ""
    assert _sequence_for_result(rec) == (None, None)
    assert _write_chain_only_pdb(prediction, tmp_path / "out.pdb", preferred_chain="") == (False, None)


def test_identical_target_subunits_are_supported(tmp_path):
    source, prediction = tmp_path / "in.pdb", tmp_path / "out.pdb"
    target = ["ALA", "GLY", "ALA"]
    write_pdb(source, {"X": target, "Y": target, "Z": target, "Q": ["SER", "THR"]})
    write_pdb(prediction, {"A": target, "B": target, "C": target, "D": ["SER", "THR"]})
    mapping = resolve_prediction_chains(
        {"input_pdb": "in.pdb", "target_chain": "X,Y,Z", "binder_chain": "Q"},
        prediction, report_dir=tmp_path,
    )
    assert mapping["binder_chain"] == "D"
    assert mapping["target_chains"] == ["A", "B", "C"]


@pytest.mark.native_library  # unaudited AF2 parser path (native_af2): unverified_* keys of an unrecorded report
@patch.dict("os.environ", {"TREX_CANONICAL_OBSERVATION_PROFILE": "native_af2",
                           "TREX_AF2_PROTOCOL": "af2_legacy_refold"})
def test_unresolved_parser_retains_quality_evidence(tmp_path, pair):
    pair[0].unlink()
    rec = parse(tmp_path)
    assert rec.bins["af2_chain_identity"] == "unresolved"
    assert "binder_chain" not in rec.artifacts
    assert not is_strict_success(rec.metrics)
    assert rec.metrics["unverified_pLDDT"] == 95.
    assert _record_binder_chain(rec) == ""


def test_target_author_numbering_is_mapped_by_sequence_not_raw_pdb_number(tmp_path):
    source, prediction = tmp_path / "input.pdb", tmp_path / "pred.pdb"
    write_pdb(source, {"A": ["HIS", "HIS"], "B": ["ALA"]})
    write_pdb(prediction, {"A": ["HIS", "HIS"], "B": ["ALA"]})
    source.write_text(source.read_text().replace("A   1", "A 370").replace("A   2", "A 433"))
    prediction.write_text(prediction.read_text().replace("A   1", "A 346").replace("A   2", "A 409"))
    report = {"input_pdb": str(source), "target_chain": "A", "binder_chain": "B"}
    chains = resolve_prediction_chains(report, prediction, report_dir=tmp_path)
    numbering = resolve_target_residue_numbering(report, prediction, report_dir=tmp_path, chain_map=chains)
    assert numbering == {"A370": "A346", "A433": "A409"}


def test_saved_chain_map_cannot_override_missing_source(tmp_path, pair):
    source, prediction, report = pair
    report["prediction_chains"] = resolve_prediction_chains(report, prediction, report_dir=tmp_path)
    source.unlink()
    with pytest.raises(ValueError, match="Cannot read chain identity"):
        resolve_prediction_chains(report, prediction, report_dir=tmp_path)


def test_runner_saves_separate_prediction_map(tmp_path, pair, monkeypatch):
    import sys
    from trex import af2_refilter_runner as runner
    source, prediction, _ = pair

    contents = prediction.read_text()
    class FakeModel:
        _model_names = ["one"]
        def prep_inputs(self, *args, **kwargs):
            pass
        def set_seq(self, **kwargs):
            pass
        def predict(self, **kwargs):
            return {"losses": {"plddt": .05, "i_pae": .1, "rmsd": 1.}}
        def save_pdb(self, path, **kwargs):
            Path(path).write_text(contents)
    monkeypatch.setitem(sys.modules, "colabdesign", SimpleNamespace(mk_af_model=lambda **kw: FakeModel(), __file__=str(tmp_path / "colabdesign/__init__.py")))
    monkeypatch.setattr(runner, "_args", lambda: SimpleNamespace(
        input_pdb=source, out_dir=tmp_path, community_root=tmp_path,
        af2_data_dir=tmp_path, target_chain="B", binder_chain="A", model_names="one",
        use_initial_guess=1, use_multimer=True, num_recycles=3, seed=0, protocol="af2_legacy_refold",
    ))
    runner.main()
    report = json.loads((tmp_path / "af2_refilter_result.json").read_text())
    assert report["binder_chain"] == "A"  # input provenance
    assert report["prediction_chains"]["binder_chain"] == "B"
    assert report["metrics"]["binder_scrmsd_ca"] == 1.


def test_unresolved_singleton_receives_no_diversity_credit(tmp_path, pair, monkeypatch):
    from trex import foldseek_clusterer as structures
    from trex.sequence_clusterer import cluster_archive_sequences
    pair[0].unlink()
    rec = legacy_record(pair[1])
    monkeypatch.setattr(structures.shutil, "which", lambda binary: "/fake/foldseek")
    monkeypatch.setattr(structures, "_binary_sha256", lambda path: "synthetic-binary")
    def unexpected_run(*args, **kwargs):
        raise AssertionError("Unresolved structures must be excluded before clustering")
    monkeypatch.setattr(structures.subprocess, "run", unexpected_run)
    result = structures.cluster_archive_pdbs([rec], target_id="synthetic")
    assert result.cluster_by_result_id == {}
    assert result.n_scope_fallback == 1
    assert result.status == "no_structures"
    sequences = cluster_archive_sequences([rec], target_id="synthetic")
    assert sequences.cluster_by_result_id == {}
    assert sequences.n_sequences == 0
