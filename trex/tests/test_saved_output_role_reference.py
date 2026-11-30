"""Saved output roles must agree with an explicitly supplied target reference."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.execution.result_processing import (
    OutputParserRegistry, WorkerOutputRequest, process_worker_output,
)
from trex.foldseek_clusterer import _record_binder_chain
from trex.output_identity import MAP_KEY, annotate_output_identity, prepare_archive_results
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.sequence_clusterer import _sequence_for_result
from trex.tests.fixtures.output_identity import _pdb, _provenance, _record


def _saved_record(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {"T": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    saved = annotate_output_identity(_record(output), target_pdb=target, target_chains=["T"])
    return target, output, saved


def _swapped_roles(record):
    mapping = json.loads(record.artifacts[MAP_KEY])
    mapping.update(binder_chain="A", target_chains=["B"])
    return replace(record, artifacts={**record.artifacts, MAP_KEY: json.dumps(mapping, sort_keys=True)})


def _assert_unresolved(record):
    assert record.bins["output_chain_identity"] == "unresolved"
    assert record.bins["output_chain_identity_error"]
    assert _record_binder_chain(record) == ""
    assert _sequence_for_result(record) == (None, None)
    for key in ("binder_chain", "binder_chain_id", "target_chains"):
        assert key not in record.artifacts and key not in record.bins


def test_saved_role_swap_cannot_label_target_as_binder(tmp_path):
    target, output, original = _saved_record(tmp_path)
    raw = replace(
        _swapped_roles(original), parent_ids=["candidate-1", "parent-1"],
        metrics={**original.metrics, "diagnostic": 0.8},
        bins={**original.bins, "foldseek_su": "old-group", "strict_sequence_cluster_id": "old-sequence",
              "native_diagnostic": "keep"},
    )
    before, structure_before = deepcopy(raw), output.read_bytes()
    checked = annotate_output_identity(raw, target_pdb=target, target_chains=["T"])
    _assert_unresolved(checked)
    assert "foldseek_su" not in checked.bins and "strict_sequence_cluster_id" not in checked.bins
    assert checked.bins["native_diagnostic"] == "keep"
    assert checked.artifacts[MAP_KEY] == raw.artifacts[MAP_KEY]
    for key in ("result_id", "parent_ids", "target_id", "method_family",
                "metrics", "gpu_h", "exit_status"):
        assert getattr(checked, key) == getattr(raw, key)
    assert raw == before and output.read_bytes() == structure_before


def test_valid_saved_renamed_roles_use_only_selected_reference_chains(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {"X": ["ALA", "GLY"], "U": ["VAL", "LEU"]})
    output = _pdb(tmp_path / "output.pdb", {"Q": ["SER", "THR"], "Y": ["ALA", "GLY"]})
    saved = annotate_output_identity(_record(output), target_pdb=target, target_chains=["X"])
    saved = replace(saved, bins={**saved.bins, "foldseek_su": "still-valid"})
    checked = annotate_output_identity(saved, target_pdb=target, target_chains=["X"])
    assert checked == saved
    assert _record_binder_chain(checked, "X") == "Q"
    assert _sequence_for_result(checked) == ("ST", "Q")
    assert checked.bins["target_chains"] == "Y"


def test_saved_target_order_and_identical_subunits_are_preserved(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {"X": ["ALA", "GLY"], "W": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb",
                  {"Y": ["ALA", "GLY"], "Z": ["ALA", "GLY"], "Q": ["SER", "THR"]})
    saved = annotate_output_identity(_record(output), target_pdb=target, target_chains=["X", "W"])
    mapping = json.loads(saved.artifacts[MAP_KEY])
    mapping["target_chains"] = ["Z", "Y"]
    saved = replace(
        saved,
        artifacts={**saved.artifacts, MAP_KEY: json.dumps(mapping, sort_keys=True)},
        bins={**saved.bins, "target_chains": "Z,Y", "foldseek_su": "valid-homomer"},
    )
    checked = annotate_output_identity(saved, target_pdb=target, target_chains=iter(["W", "X"]))
    assert checked == saved
    assert _sequence_for_result(checked) == ("ST", "Q")


def test_valid_saved_map_remains_portable_without_reference(tmp_path):
    target, _, saved = _saved_record(tmp_path)
    target.unlink()
    checked = annotate_output_identity(saved)
    assert checked == saved
    assert checked.bins["output_chain_identity"] == "verified"
    assert _sequence_for_result(checked) == ("ST", "B")


def test_changed_reference_is_checked_even_when_saved_structure_hashes_match(tmp_path):
    target, output, saved = _saved_record(tmp_path)
    structure_before = output.read_bytes()
    _pdb(target, {"T": ["SER", "THR"]})
    checked = annotate_output_identity(saved, target_pdb=target, target_chains=["T"])
    _assert_unresolved(checked)
    assert checked.artifacts[MAP_KEY] == saved.artifacts[MAP_KEY]
    assert output.read_bytes() == structure_before


def test_saved_map_still_rejects_changed_structure_with_reference(tmp_path):
    target, output, saved = _saved_record(tmp_path)
    _pdb(output, {"A": ["ALA", "GLY"], "B": ["SER", "GLY"]})
    checked = annotate_output_identity(saved, target_pdb=target, target_chains=["T"])
    _assert_unresolved(checked)
    assert checked.artifacts[MAP_KEY] == saved.artifacts[MAP_KEY]


def test_common_ingestion_rechecks_saved_roles_and_preserves_mapping_and_cost(tmp_path):
    target, _, saved = _saved_record(tmp_path)
    raw = _swapped_roles(saved)
    before = deepcopy(raw)
    candidate = ActionCandidate(candidate_id="candidate-1", hypothesis_refs=[], parent_result_id=None,
                                method_family="complexa_beam", config_delta={})
    processed = process_worker_output(
        WorkerOutputRequest(
            candidate=candidate, requested_output_directory=tmp_path,
            target=TargetConstraint("test", "protein", chain_ids=["T"]), tick_id="tick-1",
            target_pdb_path=str(target), target_chains_csv="T", binder_chain="Q", elapsed_gpu_hours=0.5,
            runtime_bucket_id="rb",
        ),
        parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    assert len(processed.result_records) == 1
    checked = processed.result_records[0]
    _assert_unresolved(checked)
    assert "input_target_chains" not in checked.artifacts
    assert "input_binder_chain" not in checked.artifacts
    assert checked.artifacts[MAP_KEY] == raw.artifacts[MAP_KEY]
    assert checked.result_id == raw.result_id and checked.metrics == raw.metrics
    assert checked.gpu_h == 0.5 and raw == before


def test_archive_preparation_rejects_saved_role_swap_without_rewriting_history(tmp_path):
    target, _, saved = _saved_record(tmp_path)
    raw = _swapped_roles(saved)
    archive = Archive(tmp_path / "archive")
    config = tmp_path / "target.json"
    config.write_text(json.dumps({"chain_ids": ["T"]}))
    _provenance(archive, target, config)
    archive.append(raw)
    source = archive.root / "result_records.jsonl"
    before = source.read_bytes()
    rows = prepare_archive_results(archive.iter_records(ResultRecord), archive.root)
    assert len(rows) == 1
    _assert_unresolved(rows[0])
    assert rows[0].artifacts[MAP_KEY] == raw.artifacts[MAP_KEY]
    assert rows[0].metrics == raw.metrics and rows[0].gpu_h == raw.gpu_h
    assert rows[0].result_id == raw.result_id and source.read_bytes() == before
    assert list(archive.iter_records(ResultRecord))[0].artifacts[MAP_KEY] == raw.artifacts[MAP_KEY]


def test_known_reference_contradiction_is_not_revived_without_reference(tmp_path):
    target, _, saved = _saved_record(tmp_path)
    rejected = annotate_output_identity(_swapped_roles(saved), target_pdb=target, target_chains=["T"])
    _assert_unresolved(rejected)
    reread = annotate_output_identity(rejected)
    _assert_unresolved(reread)
    assert reread == rejected


@pytest.mark.parametrize("provenance", ["absent", "malformed"])
def test_archive_without_usable_reference_cannot_revive_known_contradiction(tmp_path, provenance):
    target, _, saved = _saved_record(tmp_path)
    rejected = annotate_output_identity(_swapped_roles(saved), target_pdb=target, target_chains=["T"])
    _assert_unresolved(rejected)
    archive = Archive(tmp_path / "archive")
    archive.append(rejected)
    if provenance == "malformed":
        (archive.root / "run_provenance.json").write_text("{")
    before = (archive.root / "result_records.jsonl").read_bytes()
    rows = prepare_archive_results(archive.iter_records(ResultRecord), archive.root)
    assert len(rows) == 1
    _assert_unresolved(rows[0])
    assert rows[0].artifacts[MAP_KEY] == rejected.artifacts[MAP_KEY]
    assert (archive.root / "result_records.jsonl").read_bytes() == before


def test_corrected_map_can_recover_with_fresh_reference_without_status_reset(tmp_path):
    target, _, saved = _saved_record(tmp_path)
    rejected = annotate_output_identity(_swapped_roles(saved), target_pdb=target, target_chains=["T"])
    _assert_unresolved(rejected)
    corrected = replace(rejected, artifacts={**rejected.artifacts, MAP_KEY: saved.artifacts[MAP_KEY]})
    recovered = annotate_output_identity(corrected, target_pdb=target, target_chains=["T"])
    assert recovered.bins["output_chain_identity"] == "verified"
    assert "output_chain_identity_error" not in recovered.bins
    assert _sequence_for_result(recovered) == ("ST", "B")
    assert recovered.metrics == saved.metrics and recovered.gpu_h == saved.gpu_h


def test_restored_structure_requires_reference_to_clear_prior_unresolved_state(tmp_path):
    target, output, saved = _saved_record(tmp_path)
    contents = output.read_bytes()
    output.unlink()
    rejected = annotate_output_identity(saved)
    _assert_unresolved(rejected)
    output.write_bytes(contents)
    _assert_unresolved(annotate_output_identity(rejected))
    recovered = annotate_output_identity(rejected, target_pdb=target, target_chains=["T"])
    assert recovered.bins["output_chain_identity"] == "verified"
    assert "output_chain_identity_error" not in recovered.bins
    assert _sequence_for_result(recovered) == ("ST", "B")
