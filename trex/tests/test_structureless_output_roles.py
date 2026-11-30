"""Input chain labels do not become output facts for structureless results."""

from copy import deepcopy
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.execution.result_processing import (
    OutputParserRegistry, WorkerOutputRequest, process_worker_output,
)
from trex.schemas import ActionCandidate, ResultRecord, TargetConstraint
from trex.tests.fixtures.output_identity import _pdb


def _request(tmp_path, *, family="complexa_beam", **overrides):
    fields = dict(
        candidate=ActionCandidate(candidate_id="candidate-1", hypothesis_refs=[],
                                  parent_result_id=None, method_family=family, config_delta={}),
        requested_output_directory=tmp_path,
        target=TargetConstraint("test", "protein", chain_ids=["T"]),
        tick_id="tick-1", target_chains_csv="T", binder_chain="Q",
        elapsed_gpu_hours=0.75, runtime_bucket_id="test-runtime",
    )
    fields.update(overrides)
    return WorkerOutputRequest(**fields)


def _row(result_id, **overrides):
    fields = dict(
        result_id=result_id, parent_ids=["candidate-1"], target_id="test",
        method_family="complexa_beam",
        metrics={"native_score": 0.8, "diagnostic": 0.6},
        gpu_h=99.0, exit_status="ok",
    )
    fields.update(overrides)
    return ResultRecord(**fields)


def _assert_no_chain_labels(record):
    assert "input_target_chains" not in record.artifacts
    assert "input_binder_chain" not in record.artifacts
    for container in (record.artifacts, record.bins):
        assert "target_chains" not in container
        assert "binder_chain" not in container




def test_structureless_explicit_parser_roles_are_not_overwritten_or_supplemented(tmp_path):
    raw = _row("score", bins={"binder_chain": "R", "target_chains": "P"})
    before = deepcopy(raw)
    target = _pdb(tmp_path / "target.pdb", {"T": ["ALA", "GLY"]})
    processed = process_worker_output(
        _request(tmp_path, target_pdb_path=str(target)),
        parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    checked = processed.result_records[0]
    assert checked.bins["binder_chain"] == "R"
    assert "input_binder_chain" not in checked.artifacts
    assert "input_target_chains" not in checked.artifacts
    assert "target_chains" not in checked.artifacts
    assert checked.bins["target_chains"] == "P"
    assert "binder_chain" not in checked.artifacts
    assert checked.metrics == raw.metrics
    assert not hasattr(checked, 'metrics_calibrated')
    assert checked.gpu_h == pytest.approx(0.75) and raw == before


def test_structured_output_still_resolves_renamed_chains_separately_from_input(tmp_path):
    target = _pdb(tmp_path / "target.pdb", {"T": ["ALA", "GLY"]})
    output = _pdb(tmp_path / "output.pdb", {"A": ["ALA", "GLY"], "B": ["SER", "THR"]})
    raw = _row("structured", artifacts={"pdb_path": str(output)})
    processed = process_worker_output(
        _request(tmp_path, target_pdb_path=str(target)),
        parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    checked = processed.result_records[0]
    assert "input_target_chains" not in checked.artifacts
    assert "input_binder_chain" not in checked.artifacts
    assert checked.bins["target_chains"] == "A"
    assert checked.bins["binder_chain"] == "B"
    assert checked.bins["output_chain_identity"] == "verified"
    assert checked.metrics == raw.metrics and checked.gpu_h == pytest.approx(0.75)


@pytest.mark.parametrize("artifact", ["pdb_path", "cif_path"])
def test_recorded_structure_path_retains_existing_normalization_without_new_io_gate(tmp_path, artifact):
    # This compatibility path has no supplied reference; it does not verify roles.
    missing = tmp_path / ("output.pdb" if artifact == "pdb_path" else "output.cif")
    assert not missing.exists()
    raw = _row("structured", artifacts={artifact: str(missing)})
    processed = process_worker_output(
        _request(tmp_path), parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    checked = processed.result_records[0]
    assert checked.artifacts[artifact] == str(missing)
    assert "input_binder_chain" not in checked.artifacts
    assert "input_target_chains" not in checked.artifacts
    assert checked.bins["binder_chain"] == "Q"
    assert checked.bins["target_chains"] == "T"
    assert "output_chain_identity" not in checked.bins
    assert checked.gpu_h == pytest.approx(0.75)


@pytest.mark.parametrize("artifact", ["pdb_path", "cif_path"])
def test_empty_structure_path_does_not_invent_output_roles(tmp_path, artifact):
    raw = _row("score", artifacts={artifact: ""})
    processed = process_worker_output(
        _request(tmp_path), parser_registry=OutputParserRegistry(complexa=lambda *_: [raw]),
    )
    checked = processed.result_records[0]
    _assert_no_chain_labels(checked)
    assert checked.artifacts[artifact] == ""
    assert checked.metrics == raw.metrics and checked.exit_status == raw.exit_status


def test_mixed_batch_and_recovery_preserve_deduplication_and_charged_cost(tmp_path):
    rows = [_row("old"), _row("score"), _row("structured", artifacts={"pdb_path": str(tmp_path / "recorded.pdb")})]
    before = deepcopy(rows)
    registry = OutputParserRegistry(complexa=lambda *_: rows)
    request = _request(tmp_path, previously_archived_result_ids=frozenset({"old"}),
                       elapsed_gpu_hours=2.0, previously_archived_gpu_hours=0.5)
    processed = process_worker_output(request, parser_registry=registry)
    assert processed.parsed_record_count == 3 and processed.duplicate_record_count == 1
    assert [r.result_id for r in processed.result_records] == ["score", "structured"]
    assert processed.elapsed_gpu_hours_delta == pytest.approx(1.5)
    assert sum(r.gpu_h for r in processed.result_records) == pytest.approx(1.5)
    _assert_no_chain_labels(processed.result_records[0])
    assert processed.result_records[1].bins["binder_chain"] == "Q"
    archive = Archive(tmp_path / "archive")
    for record in processed.result_records:
        archive.append(record)
    restored = list(archive.iter_records(ResultRecord))
    assert sum(r.gpu_h for r in restored) == pytest.approx(1.5)
    recovered_request = replace(request,
        previously_archived_result_ids=frozenset({"old", *(r.result_id for r in restored)}),
        previously_archived_gpu_hours=2.0)
    reread = process_worker_output(recovered_request, parser_registry=registry)
    assert reread.parsed_record_count == 3 and reread.duplicate_record_count == 3
    assert reread.result_records == () and reread.elapsed_gpu_hours_delta == 0.0
    assert rows == before
