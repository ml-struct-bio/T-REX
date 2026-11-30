"""Regressions for selected history ownership and verified parent inputs."""
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.decision_memory import previous_context
from trex.execution.campaign_runtime import parent_geometry
from trex.schemas import EvidenceSummary
from trex.tests.fixtures.planner_parsing import _empty_evidence
from trex.tests.fixtures.tranche_controller import bridge


def test_previous_context_matching_history_and_owned_value(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    archive = Archive(tmp_path / "archive")
    adapter = SimpleNamespace(archive=archive)
    evidence = replace(_empty_evidence(), target_id="wanted")
    assert previous_context(adapter, evidence) is None
    for index, (target, profile, label) in enumerate([
        ("wanted", "target_frame_campaign", "old"),
        ("wanted", "target_frame_campaign", "selected"),
        ("wanted", "legacy", "wrong profile"),
        ("other", "target_frame_campaign", "wrong target"),
    ]):
        archive.append(replace(evidence, tick_id=f"tick-{index}", target_id=target,
            task_context={"profile": profile, "nested": {"labels": [label]}}))
    selected = previous_context(adapter, evidence)
    assert selected["nested"]["labels"] == ["selected"]
    selected["nested"]["labels"].append("caller mutation")
    assert previous_context(adapter, evidence)["nested"]["labels"] == ["selected"]
    borrowed = list(archive.iter_records(EvidenceSummary, copy_records=False))
    assert borrowed[1].task_context["nested"]["labels"] == ["selected"]
    assert previous_context(adapter, replace(evidence, target_id="absent")) is None
    archive.append(replace(evidence, tick_id="tick-new", task_context={
        "profile": "target_frame_campaign", "nested": {"labels": ["new append"]}}))
    assert previous_context(adapter, evidence)["nested"]["labels"] == ["new append"]


def _assert_frozen(value, source):
    assert Path(value["path"]).read_bytes() == source.read_bytes()
    assert value["sha256"] == file_sha256(source) == file_sha256(Path(value["path"]))


from trex.tests.fixtures.history_ownership_and_verified_parent_inputs import _measured_case  # noqa: F401


@pytest.mark.parametrize("reference_kind", ["same", "distinct", "other_suffix", "symlink_suffix"])
def test_native_parent_preserves_reference_paths_and_owned_outputs(bridge, tmp_path, reference_kind):
    adapter, _, source = bridge
    reference = source
    if reference_kind != "same":
        reference = tmp_path / ("reference.pdb" if reference_kind == "distinct" else "reference.cif")
        if reference_kind == "symlink_suffix":
            reference.symlink_to(source)
        else:
            extra = b"REMARK separate reference\n" if reference_kind == "distinct" else b""
            reference.write_bytes(source.read_bytes() + extra)
    row = {"method_family": "rfd4_proteina", "artifacts": {
        "pdb_path": str(source), "metric_reference_pdb": str(reference)}}
    geometry = parent_geometry(adapter, row)
    assert geometry["frozen_parent_basis"] == "native_design_input"
    _assert_frozen(geometry["frozen_parent"], source)
    _assert_frozen(geometry["frozen_metric_reference"], reference)
    assert Path(geometry["frozen_parent"]["path"]).suffix == source.suffix
    assert Path(geometry["frozen_metric_reference"]["path"]).suffix == reference.suffix
    assert geometry["frozen_parent"] is not geometry["frozen_metric_reference"]
    geometry["frozen_parent"]["sha256"] = "caller mutation"
    assert geometry["frozen_metric_reference"]["sha256"] == file_sha256(reference)


@pytest.mark.parametrize("same_reference", [False, True])
def test_measured_parent_uses_verified_input_not_prediction(bridge, tmp_path, same_reference):
    adapter, row, _, _, source, reference = _measured_case(bridge, tmp_path, same_reference=same_reference)
    geometry = parent_geometry(adapter, row)
    assert geometry["frozen_parent_basis"] == "measured_design_input_not_prediction"
    _assert_frozen(geometry["frozen_parent"], source)
    _assert_frozen(geometry["frozen_metric_reference"], reference)
    assert geometry["frozen_parent"] is not geometry["frozen_metric_reference"]


@pytest.mark.parametrize("defect", ["report_sha", "invalid_json", "bom", "source_sha", "reference_sha", "source_changed", "reference_changed"])
def test_measured_parent_preserves_integrity_rejections(bridge, tmp_path, defect):
    # Both expected hashes must be checked even when source/reference is one file.
    adapter, row, report_path, report, source, reference = _measured_case(
        bridge, tmp_path, same_reference=defect == "reference_sha")
    if defect == "report_sha":
        row["artifacts"]["af2_report_sha256"] = "0" * 64
    elif defect in {"invalid_json", "bom"}:
        raw = b"not-json" if defect == "invalid_json" else b"\xef\xbb\xbf" + report_path.read_bytes()
        report_path.write_bytes(raw)
        row["artifacts"]["af2_report_sha256"] = file_sha256(report_path)
    elif defect in {"source_sha", "reference_sha"}:
        if defect == "source_sha":
            report["execution_input"]["input_sha256"] = "0" * 64
        else:
            report["metric_audit"]["metric_reference_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report))
        row["artifacts"]["af2_report_sha256"] = file_sha256(report_path)
    else:
        changed = source if defect == "source_changed" else reference
        changed.write_bytes(changed.read_bytes() + b"REMARK changed after observation\n")
    with pytest.raises(ValueError):
        parent_geometry(adapter, row)


@pytest.mark.parametrize("unavailable", ["no_report", "failed_audit"])
def test_measured_parent_unavailable_does_not_use_prediction(bridge, tmp_path, unavailable):
    adapter, row, report_path, report, _, _ = _measured_case(bridge, tmp_path)
    if unavailable == "no_report":
        del row["artifacts"]["af2_report_path"]
    else:
        report["metric_audit"]["status"] = "failed"
        report_path.write_text(json.dumps(report))
        row["artifacts"]["af2_report_sha256"] = file_sha256(report_path)
    assert parent_geometry(adapter, row) == {
        "frozen_parent": None, "frozen_metric_reference": None,
        "frozen_parent_basis": "unavailable_L_design_input"}


def test_repeated_calls_recreate_missing_frozen_input_and_detect_corruption(bridge):
    adapter, _, source = bridge
    row = {"artifacts": {"pdb_path": str(source)}}
    original = parent_geometry(adapter, row)
    frozen_path = Path(original["frozen_parent"]["path"])
    frozen_path.unlink()
    assert parent_geometry(adapter, row) == original
    _assert_frozen(original["frozen_parent"], source)
    frozen_path.write_bytes(b"corrupted frozen input")
    with pytest.raises(ValueError, match="Frozen input corrupted"):
        parent_geometry(adapter, row)


def test_repeated_calls_observe_changed_native_source(bridge):
    adapter, _, source = bridge
    row = {"artifacts": {"pdb_path": str(source)}}
    original = parent_geometry(adapter, row)
    original_bytes = source.read_bytes()
    source.write_bytes(original_bytes + b"REMARK newer native design\n")
    current = parent_geometry(adapter, row)
    assert current["frozen_parent"]["sha256"] != original["frozen_parent"]["sha256"]
    _assert_frozen(current["frozen_parent"], source)
    assert Path(original["frozen_parent"]["path"]).read_bytes() == original_bytes


def test_single_buffer_report_replacement_uses_verified_bytes(bridge, tmp_path, monkeypatch):
    """A report replaced after it was hashed is never parsed; the frozen inputs use the verified bytes."""
    adapter, row, report_path, report, source, reference = _measured_case(bridge, tmp_path)
    replacement_source = tmp_path / "replacement_input.pdb"
    replacement_source.write_bytes(source.read_bytes() + b"REMARK unverified replacement\n")
    report["input_pdb"] = str(replacement_source)
    report["execution_input"]["input_sha256"] = file_sha256(replacement_source)
    replacement_bytes = json.dumps(report).encode("utf-8")
    original_open = Path.open
    replaced = False

    @contextmanager
    def read_then_replace(path, *args, **kwargs):
        nonlocal replaced
        with original_open(path, *args, **kwargs) as handle:
            yield handle
        if not replaced:
            replaced = True
            with original_open(report_path, "wb") as handle:
                handle.write(replacement_bytes)

    def hooked_open(path, mode="r", *args, **kwargs):
        if path == report_path and mode == "rb" and not replaced:
            return read_then_replace(path, mode, *args, **kwargs)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", hooked_open)
    geometry = parent_geometry(adapter, row)
    assert replaced
    _assert_frozen(geometry["frozen_parent"], source)
    _assert_frozen(geometry["frozen_metric_reference"], reference)
