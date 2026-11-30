"""Output chain identities survive input relabelling across the live pipeline."""

from unittest.mock import patch
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from trex.af2_chain_identity import ChainIdentityError
from trex.archive import Archive
from trex.controller import _resolve_pdb_chains
from trex.foldseek_clusterer import (
    ClusteringResult,
    _record_binder_chain,
    _write_chain_only_pdb,
)
from trex.live_tick import LiveTickConfig, run_live_tick
from trex.output_identity import (
    MAP_KEY,
    STATUS_KEY,
    annotate_output_identity,
    archive_target_reference,
    chain_sequences,
    prepare_archive_results,
    resolve_output_chains,
)
from trex.schemas import ResultRecord, TargetConstraint
from trex.sequence_clusterer import _sequence_for_result
from trex.tick.config import FoldseekConfig


from trex.tests.fixtures.output_identity import _pdb, _record, _provenance  # noqa: F401


# The structural campaign pair (structural_campaign <-> canonical_af2_binder_aligned) and the bins
# of a complete, primary canonical L row, the only strict SU evidence under it.
STRUCTURAL_PAIR = {"TREX_CAMPAIGN_GOAL_PROFILE": "structural_campaign",
                   "TREX_CANONICAL_OBSERVATION_PROFILE": "canonical_af2_binder_aligned"}
CANONICAL_L_BINS = {"observation_profile": "canonical_af2_binder_aligned", "evaluation_status": "complete",
                    "canonical_primary": "true", "canonical_evaluation_class": "strict",
                    "refilter_role": "canonical_score_conversion"}


def _canonical_record(path, rid):
    row = _record(path, rid, family="structure_refilter")
    return replace(row, bins={**row.bins, **CANONICAL_L_BINS})


@pytest.mark.parametrize("input_chain", ["A", "B", "C", "X"])
@pytest.mark.parametrize(
    "family",
    [
        "complexa_beam",
        "complexa_best_of_n",
        "complexa_fk_steering",
        "complexa_mcts",
        "bindcraft2",
        "boltzgen",
        "proteinmpnn_redesign",
    ],
)
def test_reference_sequence_identifies_relabelled_equal_length_chains(
    tmp_path, input_chain, family
):
    target = _pdb(tmp_path / "target.pdb", {input_chain: ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"Q": ["SER", "THR"], "Y": ["ALA", "GLY"]})
    raw = _record(output, family=family)
    result = annotate_output_identity(
        raw, target_pdb=target, target_chains=[input_chain]
    )
    assert _record_binder_chain(result, input_chain) == "Q"
    assert {"binder_chain", "target_chains"}.isdisjoint(result.artifacts)
    assert result.bins["target_chains"] == "Y"
    assert _sequence_for_result(result) == ("ST", "Q")
    assert result.metrics == raw.metrics and result.gpu_h == raw.gpu_h
    assert result.result_id == raw.result_id and raw.bins["target_chains"] == "B"
    assert _resolve_pdb_chains(
        output, target_pdb=target, target_chain_ids=[input_chain]
    ) == ("Y", "Q")


def test_multimer_target_and_ambiguous_binder(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {c: ["ALA", "GLY"] for c in "ABC"})
    output = _pdb(
        tmp_path / "output.pdb",
        {**{c: ["ALA", "GLY"] for c in "XYZ"}, "D": ["SER", "THR"]},
    )
    assert resolve_output_chains(output, target, "ABC")["binder_chain"] == "D"
    _pdb(output, {c: ["ALA", "GLY"] for c in "XYZD"})
    with pytest.raises(ChainIdentityError, match="unique binder"):
        resolve_output_chains(output, target, "ABC")


def test_missing_complexa_metadata_cannot_choose_input_target_fallback(tmp_path):
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA"], "B": ["SER"]})
    assert _record_binder_chain(_record(output), "A") == ""
    assert _write_chain_only_pdb(
        output, tmp_path / "binder.pdb", preferred_chain="Q"
    ) == (False, None)


def test_portable_map_checks_output_and_prevents_stale_sequence_use(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    result = annotate_output_identity(
        _record(output), target_pdb=target, target_chains=["B"]
    )
    target.unlink()
    result.bins["binder_sequence"] = "AG"
    assert _sequence_for_result(result) == ("ST", "B")
    assert annotate_output_identity(result).bins["output_chain_identity"] == "verified"
    _pdb(output, {"A": ["ALA", "GLY"], "B": ["SER", "GLY"]})
    assert _record_binder_chain(result) == ""
    assert _sequence_for_result(result) == (None, None)


def test_archive_reference_cache_rechecks_changed_assets(tmp_path):
    archive = Archive(tmp_path / "archive")
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"chain_ids": ["B"]}))
    _provenance(archive, target, config)
    assert archive_target_reference(archive.root) == (target, ("B",))
    _pdb(target, {"B": ["ALA", "SER"]})
    with pytest.raises(ChainIdentityError, match="hash mismatch"):
        archive_target_reference(archive.root)


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_identity_rejects_same_size_rewrite_with_preserved_mtime(tmp_path, suffix):
    """Repacked/copied files may keep stat metadata despite different sequences."""
    from Bio.PDB import MMCIFIO, PDBParser

    target = _pdb(tmp_path / "target.pdb", {"A": ["ALA", "GLY"]})
    pdb = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    output = pdb
    if suffix == ".cif":
        output = tmp_path / "output.cif"
        writer = MMCIFIO()
        writer.set_structure(PDBParser(QUIET=True).get_structure("output", pdb))
        writer.save(str(output))
    record = annotate_output_identity(_record(output), target_pdb=target, target_chains=["A"])
    assert record.bins["output_chain_identity"] == "verified"
    before = output.stat()
    output.write_text(output.read_text().replace("THR", "GLY"))
    os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert output.stat().st_size == before.st_size
    assert annotate_output_identity(record).bins["output_chain_identity"] == "unresolved"
    assert _sequence_for_result(record) == (None, None)


def test_verified_role_reuse_rechecks_output_target_and_current_record(tmp_path, monkeypatch):
    from trex import file_memo, output_identity

    target = _pdb(tmp_path / "target.pdb", {"A": ["ALA", "GLY"], "C": ["SER", "THR"]})
    output = _pdb(tmp_path / "output.pdb", {"X": ["ALA", "GLY"], "Y": ["SER", "THR"]})
    raw = _record(output)
    monkeypatch.setattr(file_memo, "settled", lambda sig, now: sig is not None)
    with patch.object(output_identity, "resolve_output_chains", wraps=resolve_output_chains) as check:
        def run(row, *chains):
            return annotate_output_identity(row, target_pdb=target, target_chains=chains)

        first = run(raw, "A")
        assert first.bins["binder_chain"] == "Y"
        changed_bins = run(replace(raw, bins={"example": "updated"}), "A")
        assert changed_bins.bins["example"] == "updated" and check.call_count == 1
        assert run(raw, "C").bins["binder_chain"] == "X"
        assert run(replace(raw, artifacts={**raw.artifacts, MAP_KEY: "invalid"}), "A").bins[STATUS_KEY] == "unresolved"
        copied = tmp_path / "replacement.pdb"
        _pdb(copied, {"X": ["ALA", "GLY"], "Y": ["ALA", "GLY"]})
        copied.replace(output)
        assert run(raw, "A").bins[STATUS_KEY] == "unresolved"
        output.unlink()
        assert run(raw, "A").bins[STATUS_KEY] == "unresolved"
        _pdb(output, {"X": ["ALA", "GLY"], "Y": ["SER", "THR"]})
        assert run(raw, "A") == first
        file_memo.clear()
        assert run(raw, "A") == first
        _pdb(target, {"A": ["TRP", "GLY"]})
        assert run(raw, "A").bins[STATUS_KEY] == "unresolved"


@pytest.mark.parametrize("asset", ["pdb", "config"])
def test_reference_hash_rechecked_with_preserved_stat_metadata(tmp_path, asset):
    archive = Archive(tmp_path / "archive")
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"chain_ids": ["B"]}))
    _provenance(archive, target, config)
    assert archive_target_reference(archive.root) == (target, ("B",))
    changed = target if asset == "pdb" else config
    before = changed.stat()
    changed.write_text(changed.read_text().replace("GLY", "SER") if asset == "pdb" else changed.read_text().replace('"B"', '"A"'))
    os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert changed.stat().st_size == before.st_size
    with pytest.raises(ChainIdentityError, match="hash mismatch"):
        archive_target_reference(archive.root)


@patch.dict("os.environ", STRUCTURAL_PAIR)
def test_real_live_tick_recovers_legacy_roles_before_clustering(tmp_path, monkeypatch, capsys):
    """The actual evidence caller does not cluster two copied targets."""
    archive = Archive(tmp_path / "archive")
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"chain_ids": ["B"]}))
    _provenance(archive, target, config)
    for rid, binder in [("r1", ["SER", "THR"]), ("r2", ["VAL", "LEU"])]:
        output = _pdb(tmp_path / (rid + ".pdb"), {"A": ["ALA", "GLY"], "B": binder})
        archive.append(_canonical_record(output, rid))
    before = (archive.root / "result_records.jsonl").read_bytes()
    selected = []

    def cluster(rows, **kwargs):
        groups = {}
        for row in rows:
            if row.result_id not in kwargs["only_result_ids"]:
                continue
            chain = _record_binder_chain(row, kwargs["binder_chain_id"])
            selected.append(chain)
            assert chain == "B"
            sequence = chain_sequences(Path(row.artifacts["pdb_path"]))[chain]
            groups[row.result_id] = "foldseek:" + "-".join(sequence)
        return ClusteringResult(
            groups,
            len(groups),
            len(set(groups.values())),
            "ok",
            structure_scope="binder_chain",
        )

    monkeypatch.setattr("trex.clustering_cache.cluster_archive_pdbs_cached", cluster)
    result = run_live_tick(
        archive,
        TargetConstraint("test", "protein", chain_ids=["B"]),
        tick_id="tick1",
        tick_id_int=1,
        elapsed_wall_h=1.0,
        remaining_wall_h=47.0,
        cfg=LiveTickConfig(foldseek=FoldseekConfig(binary="fixture")),
        evidence_only=True,
    )
    lines = capsys.readouterr().err.splitlines()
    timing, = [json.loads(line.removeprefix("[tick_preparation] ")) for line in lines
               if line.startswith("[tick_preparation] ")]
    assert timing["tick_id"] == "tick1" and timing["evidence_only"] is True
    assert {"archive_load", "result_references", "output_identity", "clustering"} <= {
        step["name"] for step in timing["stages"]}
    assert all(step["duration_s"] >= 0 for step in timing["stages"])
    assert selected and result["evidence"]["run_su_count"] == 2
    assert (archive.root / "result_records.jsonl").read_bytes() == before
    assert all(
        MAP_KEY in row.artifacts
        for row in prepare_archive_results(
            archive.iter_records(ResultRecord), archive.root
        )
    )


def test_ingestion_records_output_roles_without_input_label_copies(tmp_path):
    from trex.execution.result_processing import (
        OutputParserRegistry,
        WorkerOutputRequest,
        process_worker_output,
    )
    from trex.tests.fixtures.result_processing import _candidate

    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    raw = _record(output)
    processed = process_worker_output(
        WorkerOutputRequest(
            candidate=_candidate("complexa_beam"),
            runtime_bucket_id="rb",
            requested_output_directory=tmp_path,
            target=TargetConstraint("test", "protein", chain_ids=["B"]),
            tick_id="t1",
            target_pdb_path=str(target),
            target_chains_csv="B",
            elapsed_gpu_hours=0.5,
        ),
        parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    record = processed.result_records[0]
    assert "input_target_chains" not in record.artifacts
    assert record.bins["target_chains"] == "A"
    assert record.bins["binder_chain"] == "B"
    assert record.bins["output_chain_identity"] == "verified"
    assert record.result_id == raw.result_id and record.metrics == raw.metrics
    assert record.gpu_h == 0.5


def test_unresolved_identity_clears_stale_credit_and_cannot_enter_export(tmp_path):
    from trex.export_best_n import export_best_n
    from trex.panel import ProductionPanelConfig, _hard_gate_failure

    archive = Archive(tmp_path / "archive")
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["ALA", "GLY"]})
    record = replace(
        _record(output), bins={"foldseek_su": "stale", "strict_sequence_cluster_id": "stale"}
    )
    record = annotate_output_identity(record, target_pdb=target, target_chains=["B"])
    assert record.bins["output_chain_identity"] == "unresolved"
    assert "foldseek_su" not in record.bins and "strict_sequence_cluster_id" not in record.bins
    assert _record_binder_chain(record) == ""
    assert (
        _hard_gate_failure(record, ProductionPanelConfig())
        == "unresolved_output_chain_identity"
    )
    archive.append(record)
    result = export_best_n(
        archive,
        target_id="test",
        n=1,
        out_dir=tmp_path / "export",
        annotate_dedup=False,
    )
    assert result["n_exported"] == 0


@pytest.mark.parametrize("formatting", ["standard", "blank_lines", "no_hash_separators"])
def test_mmcif_output_roles_and_sequence(tmp_path, formatting):
    from Bio.PDB import MMCIFIO, PDBParser

    target = _pdb(tmp_path / "target.pdb", {"C": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "D": ["SER", "THR"]})
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("output", output))
    cif = tmp_path / "output.cif"
    writer.save(str(cif))
    if formatting == "blank_lines":
        cif.write_text(cif.read_text().replace("ATOM ", "\nATOM "))
    elif formatting == "no_hash_separators":
        cif.write_text(cif.read_text().replace("#\n", "\n") + "_audit.creation_method fixture\n")
    record = annotate_output_identity(
        _record(cif), target_pdb=target, target_chains=["C"]
    )
    assert _record_binder_chain(record) == "D"
    assert _sequence_for_result(record) == ("ST", "D")


@patch.dict("os.environ", STRUCTURAL_PAIR)
def test_live_tick_does_not_trust_partial_chain_identity(tmp_path, monkeypatch):
    import trex.evidence_reducer as reducer

    archive = Archive(tmp_path / "archive")
    target = _pdb(tmp_path / "target.pdb", {"B": ["ALA", "GLY"]})
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"chain_ids": ["B"]}))
    _provenance(archive, target, config)
    valid = _pdb(tmp_path / "valid.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    ambiguous = _pdb(
        tmp_path / "ambiguous.pdb", {"A": ["ALA", "GLY"], "B": ["ALA", "GLY"]}
    )
    archive.append(_canonical_record(valid, "valid"))
    archive.append(
        replace(_canonical_record(ambiguous, "ambiguous"), bins={**CANONICAL_L_BINS, "foldseek_su": "stale"})
    )
    # The one resolved binder takes the real clusterer's singleton shortcut.
    # The ambiguous second structure must be rejected before that shortcut.
    result = run_live_tick(
        archive,
        TargetConstraint("test", "protein", chain_ids=["B"]),
        tick_id="tick1",
        tick_id_int=1,
        elapsed_wall_h=1.0,
        remaining_wall_h=47.0,
        cfg=LiveTickConfig(foldseek=FoldseekConfig(binary="true")),
        evidence_only=True,
    )
    evidence = result["evidence"]
    assert evidence["run_su_count"] == 1
