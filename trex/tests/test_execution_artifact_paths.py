"""Execution paths retain exact evidence across diagnosis, reporting and restart.

These CPU fixtures exercise real readers and receipt writers; they launch no
backend, predictor, provider or GPU.
"""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.archive import Archive
from trex.evidence.refinement_cost import launch_measurements
from trex.execution.artifact_paths import (
    artifact_directory,
    progress_artifact,
    resolve_worker_log,
    worker_receipt_path,
)
from trex.execution.failure_evidence import _classify_worker_failure
from trex.execution.worker_accounting import launch_key
from trex.execution.worker_receipts import (
    observe_worker,
    receipt_path,
    restore_dispatch_records,
    valid_receipt,
)
from trex.reporting.execution_files import collect_execution_files
from trex.schemas import ActionCandidate, DispatchRecord


def _dispatch(output, *, progress=None, log=None):
    return {
        "dispatch_id": "D", "tick_id": "T", "candidate_id": "C", "status": "started",
        "worker_slot": "0", "worker_started_at": 100.0,
        "output_dir": str(output) if output is not None else None,
        "progress_path": str(progress) if progress is not None else None,
        "worker_log_path": str(log) if log is not None else None,
    }


def _slot(dispatch):
    return SimpleNamespace(
        proc=SimpleNamespace(
            _trex_progress_path=Path(dispatch["progress_path"]) if dispatch.get("progress_path") else None,
            _trex_worker_log_path=Path(dispatch["worker_log_path"]) if dispatch.get("worker_log_path") else None,
        ),
        out_dir=dispatch.get("output_dir"), tick_id=dispatch["tick_id"], slot_id=0,
        launched_at=dispatch["worker_started_at"],
        cand=SimpleNamespace(candidate_id=dispatch["candidate_id"]),
    )


def _report(root, dispatch, results=()):
    return collect_execution_files(root, [dispatch], [], list(results), [])["rows"][0]


def _references_to(row, path):
    return [ref for ref in row["files"] if ref["path"] == str(path)]


@pytest.mark.parametrize("exists", [False, True], ids=["missing", "present"])
def test_explicit_log_never_borrows_another_files_failure(tmp_path, exists):
    output = tmp_path / "worker" / "nested" / "results"
    output.mkdir(parents=True)
    explicit = tmp_path / "worker" / "chosen.log"
    alternative = output.parent / "worker.log"
    alternative.write_text("CUDA out of memory: unrelated log\n")
    if exists:
        explicit.write_text("chosen log has no classified failure\n")
    dispatch = _dispatch(output, log=explicit)
    before = deepcopy(dispatch)

    bins, artifacts = _classify_worker_failure(_slot(dispatch), return_code=1)
    row = _report(tmp_path, dispatch)

    assert bins["failure_category"] == "unknown"
    assert artifacts.get("worker_log") == (str(explicit) if exists else None)
    [reference] = _references_to(row, explicit)
    assert reference["recorded"] is True
    assert reference["status"] == ("present" if exists else "missing")
    assert not _references_to(row, alternative)
    if not exists:
        assert "FileNotFoundError" in bins["failure_diagnostic_read_error"]
    assert dispatch == before


@pytest.mark.parametrize("metadata", ["absent", "null"])
@pytest.mark.parametrize("layout", ["root", "results", "complexa"])
def test_unrecorded_log_has_the_same_derived_location_in_diagnosis_and_report(
    tmp_path, metadata, layout
):
    worker = tmp_path / "worker"
    worker.mkdir()
    output = worker if layout == "root" else worker / ("results" if layout == "results" else "inference/native")
    output.mkdir(parents=True, exist_ok=True)
    progress = worker / "trex_progress.jsonl" if layout == "complexa" else None
    log = worker / "worker.log"
    log.write_text("CUDA out of memory: exact legacy worker log\n")
    dispatch = _dispatch(output, progress=progress)
    if metadata == "absent":
        dispatch.pop("worker_log_path")
    before = deepcopy(dispatch)

    bins, artifacts = _classify_worker_failure(_slot(dispatch), return_code=1)
    row = _report(tmp_path, dispatch)

    assert bins["failure_category"] == "oom"
    assert artifacts["worker_log"] == str(log)
    [reference] = _references_to(row, log)
    assert reference["recorded"] is False
    assert reference["status"] == "present"
    raw_log = next(ref for ref in row["files"] if ref["source"] == "DispatchRecord.worker_log_path")
    assert raw_log["presence"] == ("missing" if metadata == "absent" else "null")
    assert raw_log["status"] == "unrecorded"
    assert dispatch == before


def test_legacy_results_log_inside_results_wins_before_parent_fallback(tmp_path):
    output = tmp_path / "worker" / "results"
    output.mkdir(parents=True)
    selected = output / "worker.log"
    selected.write_text("primary log without an OOM signature\n")
    alternative = output.parent / "worker.log"
    alternative.write_text("CUDA out of memory: other file\n")
    dispatch = _dispatch(output)

    bins, artifacts = _classify_worker_failure(_slot(dispatch), return_code=1)
    row = _report(tmp_path, dispatch)

    assert bins["failure_category"] == "unknown"
    assert artifacts["worker_log"] == str(selected)
    assert len(_references_to(row, selected)) == 1
    assert not _references_to(row, alternative)


def test_no_paths_do_not_invent_a_worker_file(tmp_path):
    dispatch = _dispatch(None)
    bins, artifacts = _classify_worker_failure(_slot(dispatch), return_code=1)
    row = _report(tmp_path, dispatch)

    assert bins["failure_category"] == "unknown" and not artifacts
    assert resolve_worker_log() == (None, None)
    assert worker_receipt_path() is None and artifact_directory() is None
    assert all(ref["path"] is None for ref in row["files"])


def test_report_does_not_probe_relative_paths_against_its_own_cwd(tmp_path, monkeypatch):
    dispatch = _dispatch("relative/results")
    original = Path.stat

    def absolute_only(path, *args, **kwargs):
        assert path.is_absolute(), f"relative archive path was probed: {path}"
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", absolute_only)
        selected, error = resolve_worker_log(output_dir="relative/results", probe_relative=False)
        row = _report(tmp_path, dispatch)

    assert selected == Path("relative/results/worker.log") and error is None
    [reference] = _references_to(row, selected)
    assert reference["recorded"] is False
    assert reference["status"] == "unresolved_relative_base"
    assert reference["resolved_path"] is None


def test_stat_error_keeps_primary_log_and_does_not_borrow_parent(tmp_path, monkeypatch):
    output = tmp_path / "worker" / "results"
    output.mkdir(parents=True)
    primary = output / "worker.log"
    primary.write_text("primary has no classified error\n")
    alternative = output.parent / "worker.log"
    alternative.write_text("CUDA out of memory: parent must not be borrowed\n")
    original = Path.stat

    def unavailable(path, *args, **kwargs):
        if path == primary:
            raise PermissionError("synthetic inaccessible primary metadata")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", unavailable)
        selected, error = resolve_worker_log(output_dir=output)
        bins, artifacts = _classify_worker_failure(_slot(_dispatch(output)), return_code=1)
        row = _report(tmp_path, _dispatch(output))

    assert selected == primary and error.startswith("PermissionError:")
    assert bins["failure_category"] == "unknown"
    assert "PermissionError" in bins["failure_diagnostic_read_error"]
    assert artifacts["worker_log"] == str(primary)
    assert len(_references_to(row, primary)) == 1
    assert not _references_to(row, alternative)


@pytest.mark.parametrize("layout", ["root", "results", "wrapper", "complexa", "historical_alias"])
def test_receipt_location_identity_and_cost_survive_report_and_exact_restore(tmp_path, layout):
    archive = Archive(tmp_path / "archive")
    worker = archive.root / "worker_outputs" / "execution"
    worker.mkdir(parents=True)
    progress = None
    if layout == "root":
        output = worker
    elif layout == "results":
        output = worker / "results"
    elif layout == "wrapper":
        output = worker / "C"
    elif layout == "complexa":
        output = worker / "inference" / "native"
        progress = worker / "trex_progress.jsonl"
    else:
        backend = tmp_path / "backend"
        backend.mkdir()
        alias = tmp_path / "backend-alias"
        alias.symlink_to(backend, target_is_directory=True)
        output = alias / "inference" / "native"
        progress = worker / "trex_progress.jsonl"
    output.mkdir(parents=True, exist_ok=True)
    log = worker / "worker.log"
    log.write_text("original execution log\n")
    dispatch = DispatchRecord(**_dispatch(output, progress=progress, log=log))
    raw = asdict(dispatch)
    slot = _slot(raw)
    slot.dispatch_record = dispatch
    candidate = ActionCandidate("C", [], None, "complexa_beam", {})
    archive.append(candidate)
    expected_directory = worker if progress is not None else output
    expected = expected_directory / "trex_worker_state.json"
    key = launch_key(slot)

    assert progress is None or not progress.exists()
    observe_worker(slot, now=136.0, return_code=0)
    assert receipt_path(slot) == expected
    assert worker_receipt_path(output_dir=str(output), progress_path=str(progress) if progress else None) == expected
    receipt_bytes = expected.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert receipt["worker_launch_key"] == key
    assert receipt["output_dir"] == str(output)
    assert receipt["elapsed_gpu_h"] == pytest.approx(.01)
    assert valid_receipt(receipt, slot)
    if expected_directory != worker:
        assert not (worker / "trex_worker_state.json").exists()
    if layout == "historical_alias":
        assert str(output) != str(output.resolve())

    result = {"result_id": "R", "parent_ids": ["C"], "gpu_h": .01,
              "bins": {"worker_launch_key": key}, "artifacts": {}}
    row = _report(archive.root, raw, [result])
    assert row["receipt"]["status"] == "validated"
    assert row["worker_launch_key"] == key
    assert row["results"][0]["result_record"] == result
    assert row["dispatch_record"] == raw

    restore_dispatch_records(archive)
    assert list(archive.iter_records(DispatchRecord)) == [dispatch]
    records = archive.root / "dispatch_records.jsonl"
    first = records.read_bytes()
    restore_dispatch_records(archive)
    assert records.read_bytes() == first
    assert expected.read_bytes() == receipt_bytes


def test_progress_owned_artifacts_require_recorded_progress_not_an_existing_file(tmp_path):
    progress = tmp_path / "worker" / "never-written.jsonl"
    expected = progress.parent / "refinement_checkpoints"
    assert not progress.exists()
    assert progress_artifact(progress, "refinement_checkpoints") == expected
    assert progress_artifact(None, "refinement_checkpoints") is None
    assert progress_artifact("", "refinement_checkpoints") is None


@pytest.mark.parametrize("explicit", ["missing", "present", "unrecorded"])
def test_refinement_cost_uses_the_recorded_log_instead_of_a_neighbor(tmp_path, explicit):
    worker = tmp_path / "worker"
    worker.mkdir()
    chosen = worker / "custom.log"
    (worker / "worker.log").write_text("Refined sample 1/1 in 99.0s\n")
    if explicit == "present":
        chosen.write_text("Refined sample 1/1 in 21.0s\n")
    dispatch = DispatchRecord(
        **_dispatch(worker / "inference/native", progress=worker / "trex_progress.jsonl",
                    log=chosen if explicit != "unrecorded" else None),
        method_family="complexa_beam",
    )
    (worker / "launch_configuration.json").write_text(json.dumps({
        "candidate_id": "C", "effective_config": {"nsamples": 1, "beam_width": 1},
        "phase_workload": {"refinement_enabled": True},
    }))
    (worker / "trex_worker_state.json").write_text(json.dumps({
        "candidate_id": "C", "started_at": 100.0, "elapsed_gpu_h": .1,
        "return_code": 0, "dispatch_record": {"dispatch_id": "D"},
    }))

    [row] = launch_measurements([dispatch])

    assert row["refined_s"] == {"missing": (), "present": (21.0,), "unrecorded": (99.0,)}[explicit]
    assert row["worker_gpu_s"] == pytest.approx(360.0)


@pytest.mark.parametrize(
    "kind,error_name,report_status",
    [("nul", "ValueError", "unresolved_invalid_path"),
     ("unencodable", "UnicodeEncodeError", "unresolved_unreadable"),
     ("directory", "IsADirectoryError", "present"),
     ("unreadable", "PermissionError", "present")],
)
def test_unusable_explicit_log_does_not_crash_or_borrow_other_failure(
    tmp_path, monkeypatch, kind, error_name, report_status
):
    output = tmp_path / "worker" / "results"
    output.mkdir(parents=True)
    alternate = output.parent / "worker.log"
    alternate.write_text("CUDA out of memory: must not be borrowed\n")
    name = {"nul": "bad\x00.log", "unencodable": "bad\ud800.log"}.get(kind, "chosen-log")
    explicit = output.parent / name
    if kind == "directory":
        explicit.mkdir()
    elif kind == "unreadable":
        explicit.write_text("CUDA out of memory: unreadable evidence\n")
    original_open = Path.open

    def open_with_denial(path, *args, **kwargs):
        if kind == "unreadable" and path == explicit:
            raise PermissionError("synthetic explicit-log read denial")
        return original_open(path, *args, **kwargs)

    dispatch = _dispatch(output, log=explicit)
    before = deepcopy(dispatch)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_with_denial)
        bins, artifacts = _classify_worker_failure(_slot(dispatch), return_code=1)
        row = _report(tmp_path, dispatch)

    assert bins["failure_category"] == "unknown"
    assert error_name in bins["failure_diagnostic_read_error"]
    assert "worker_log" not in artifacts
    [reference] = _references_to(row, explicit)
    assert reference["recorded"] is True and reference["status"] == report_status
    assert not _references_to(row, alternate)
    assert dispatch == before


@pytest.mark.parametrize("invalid", [False, True, 0, 7, [], ["other.log"]])
def test_malformed_explicit_log_is_not_treated_as_unrecorded(tmp_path, invalid):
    output = tmp_path / "worker" / "results"
    output.mkdir(parents=True)
    alternate = output.parent / "worker.log"
    alternate.write_text("CUDA out of memory: invalid path must not borrow this\n")
    dispatch = _dispatch(output)
    slot = _slot(dispatch)
    dispatch["worker_log_path"] = invalid
    slot.proc._trex_worker_log_path = invalid
    before = deepcopy(dispatch)

    selected, error = resolve_worker_log(output_dir=output, worker_log_path=invalid)
    bins, artifacts = _classify_worker_failure(slot, return_code=1)
    row = _report(tmp_path, dispatch)

    assert selected is None and error.startswith("TypeError:")
    assert bins["failure_category"] == "unknown"
    assert "TypeError" in bins["failure_diagnostic_read_error"]
    assert "worker_log" not in artifacts
    reference = next(ref for ref in row["files"] if ref["source"] == "DispatchRecord.worker_log_path")
    assert reference["path"] == invalid and reference["recorded"] is True
    assert reference["status"] == "unresolved_invalid_path"
    assert not _references_to(row, alternate)
    assert dispatch == before
