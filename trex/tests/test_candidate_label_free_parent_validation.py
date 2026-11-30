"""Real parent validation keeps input authority; derived labels do not gate it.

Synthetic CPU fixtures exercise Build, frozen files, snapshots and approved
payloads; no native predictor, provider or GPU worker is run.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from trex import campaign_contract
from trex.af2_observation import file_sha256
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions
from trex.execution.dispatch import PermanentDispatchSkip
from trex.identity import digest
from trex.schemas import ActionCandidate, HypothesisCard, ResultRecord, to_jsonable
from trex.record_reconstruction import _reconstruct
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import action, bridge, campaign, launch  # noqa: F401
from trex.tests.fixtures.feasibility_authority import adaptive_checked_campaign

BINDINGS = {"snapshot_id", "execution_parent_ref", "primary_comparison_ref",
            "frozen_parent", "frozen_metric_reference"}
LABELS = {"parent_selection_source", "frozen_parent_basis"}


def parent_case(campaign, tmp_path, *, measured=False, different_reference=False):
    adapter, evidence = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    source_bytes = Path(original.artifacts["pdb_path"]).read_bytes()
    design = tmp_path / "design-input.pdb"
    design.write_bytes(source_bytes + b"REMARK actual design input\n")
    reference = design
    if different_reference:
        reference = tmp_path / "metric-reference.pdb"
        reference.write_bytes(source_bytes + b"REMARK independently frozen RMSD reference\n")
    paths = {"design": design, "reference": reference}
    artifacts = {"pdb_path": str(design), "metric_reference_pdb": str(reference),
                 "metric_reference_sha256": file_sha256(reference)}
    family = "fake_generator"
    if measured:
        prediction = tmp_path / "af2-prediction.pdb"
        prediction.write_bytes(source_bytes + b"REMARK prediction must not become redesign input\n")
        report = tmp_path / "af2-report.json"
        report.write_text(json.dumps({"input_pdb": str(design),
            "execution_input": {"input_sha256": file_sha256(design)},
            "metric_audit": {"status": "passed", "metric_reference_pdb": str(reference),
                             "metric_reference_sha256": file_sha256(reference)}}))
        artifacts = {"pdb_path": str(prediction), "af2_report_path": str(report),
                     "af2_report_sha256": file_sha256(report)}
        family = "structure_refilter"
        paths.update(prediction=prediction, report=report)
    parent = replace(original, result_id="parent-case", method_family=family, artifacts=artifacts)
    adapter.archive.append(parent)
    context = runtime.project(adapter, evidence)
    evidence = replace(evidence, task_context=context)
    row = next(item for item in context["input_rows"] if item["ref"]["local_id"] == parent.result_id)
    card = HypothesisCard("parent-case-question", 2, "Redesign the exact measured design input", ["evidence"],
        proposals=[{"method_family": "proteinmpnn_redesign", "config_delta": {"num_sequences": 2},
                    "execution_parent_ref": row["ref"]}], comparison_refs=[{"ref": row["ref"]}])
    adapter.archive.append(card)
    [candidate], rejected = campaign_contract.build_with_rejections([card], evidence)
    assert rejected == []
    return adapter, evidence, card, candidate, paths, parent


@pytest.mark.parametrize("measured", [False, True])
@pytest.mark.parametrize("different_reference", [False, True])
def test_new_parent_bindings_validate_same_and_different_design_references(
        campaign, tmp_path, measured, different_reference):
    adapter, evidence, _, candidate, paths, _ = parent_case(campaign, tmp_path,
        measured=measured, different_reference=different_reference)
    assert set(candidate.intent_contract) == BINDINGS
    before = to_jsonable(candidate)
    parent_path, parent_id = runtime.validate_parent(adapter, candidate)
    assert parent_id == candidate.parent_result_id == "parent-case"
    assert file_sha256(parent_path) == file_sha256(paths["design"])
    assert candidate.intent_contract["frozen_metric_reference"]["sha256"] == file_sha256(paths["reference"])
    assert (candidate.intent_contract["frozen_parent"] == candidate.intent_contract["frozen_metric_reference"]) == (not different_reference)
    if measured:
        assert file_sha256(parent_path) != file_sha256(paths["prediction"])
    row = next(item for item in evidence.task_context["input_rows"]
               if item["ref"]["local_id"] == parent_id)
    assert row["frozen_parent_basis"] == ("measured_design_input_not_prediction" if measured else "native_design_input")
    assert to_jsonable(candidate) == before


@pytest.mark.parametrize("labels", [{}, {"parent_selection_source": None, "frozen_parent_basis": None},
    {"parent_selection_source": "recorded historical source", "frozen_parent_basis": "wrong-basis-label"},
    {"parent_selection_source": "explicit_execution_parent_ref", "frozen_parent_basis": "native_design_input"}])
def test_past_missing_null_and_mismatched_labels_do_not_override_valid_geometry(campaign, labels):
    adapter, _, _, candidate = compiled(campaign)
    recorded = replace(candidate, intent_contract={**candidate.intent_contract, **labels})
    before, before_hash = to_jsonable(recorded), digest(to_jsonable(recorded))
    path, parent_id = runtime.validate_parent(adapter, recorded)
    assert path.is_file() and parent_id == candidate.parent_result_id
    assert to_jsonable(recorded) == before and digest(to_jsonable(recorded)) == before_hash
    assert recorded.candidate_id == candidate.candidate_id


def test_changing_only_derived_input_row_basis_preserves_build_id_and_execution(campaign, monkeypatch):
    adapter, evidence, card, candidate = compiled(campaign)
    original_geometry = runtime.parent_geometry
    def relabeled_geometry(*args, **kwargs):
        return {**original_geometry(*args, **kwargs), "frozen_parent_basis": "different-derived-explanation"}
    monkeypatch.setattr(runtime, "parent_geometry", relabeled_geometry)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    [rebuilt], rejected = campaign_contract.build_with_rejections([card], evidence)
    assert rejected == []
    assert rebuilt.candidate_id == candidate.candidate_id
    assert rebuilt.config_delta == candidate.config_delta
    assert rebuilt.parent_result_id == candidate.parent_result_id
    assert rebuilt.intent_contract["frozen_parent"] == candidate.intent_contract["frozen_parent"]
    assert rebuilt.intent_contract["frozen_metric_reference"] == candidate.intent_contract["frozen_metric_reference"]
    assert not LABELS.intersection(rebuilt.intent_contract)
    assert runtime.validate_parent(adapter, rebuilt) == runtime.validate_parent(adapter, candidate)


@pytest.mark.parametrize("damage", ["namespace", "parent_id", "row_hash", "snapshot_missing", "snapshot_bytes",
    "archive_row", "design_source", "frozen_design", "reference_source", "frozen_reference",
    "missing_design_binding", "missing_reference_binding", "forged_reference"])
def test_label_removal_does_not_accept_actual_parent_or_file_tampering(campaign, tmp_path, monkeypatch, damage):
    adapter, _, _, candidate, paths, parent = parent_case(campaign, tmp_path, different_reference=True)
    assert runtime.validate_parent(adapter, candidate)[1] == parent.result_id
    contract = deepcopy(candidate.intent_contract)
    contract.update(parent_selection_source="wrong-irrelevant-label", frozen_parent_basis=None)
    candidate = replace(candidate, intent_contract=contract)
    if damage == "namespace":
        contract["execution_parent_ref"]["archive_id"] = "22222222-2222-4222-8222-222222222222"
    elif damage == "parent_id":
        candidate = replace(candidate, parent_result_id="another-parent")
    elif damage == "row_hash":
        contract["execution_parent_ref"]["row_sha256"] = "e"*64
    elif damage == "snapshot_missing":
        contract["snapshot_id"] = "e"*64
    elif damage == "snapshot_bytes":
        snapshot_path = adapter.archive.root / "evidence_snapshots" / (contract["snapshot_id"] + ".json")
        snapshot = json.loads(snapshot_path.read_text())
        entry = next(item for item in snapshot["entries"] if item["ref"]["kind"] == "result"
                     and item["ref"]["local_id"] == parent.result_id)
        entry["row"]["metrics"]["pLDDT"] = 1.
        snapshot_path.write_text(json.dumps(snapshot))
    elif damage == "archive_row":
        # Normal append already rejects duplicate IDs. Simulate a corrupted read
        # to exercise dispatch's independent exact-snapshot row comparison.
        original_iter = adapter.archive.iter_records
        def changed_records(record_type, *args, **kwargs):
            for row in original_iter(record_type, *args, **kwargs):
                yield (replace(row, metrics={**row.metrics, "pLDDT": 1.})
                       if record_type is ResultRecord and row.result_id == parent.result_id else row)
        monkeypatch.setattr(adapter.archive, "iter_records", changed_records)
    elif damage == "design_source":
        paths["design"].write_bytes(paths["design"].read_bytes() + b"REMARK changed source\n")
    elif damage == "frozen_design":
        path = Path(contract["frozen_parent"]["path"])
        path.write_bytes(path.read_bytes() + b"REMARK corrupted frozen input\n")
    elif damage == "reference_source":
        paths["reference"].write_bytes(paths["reference"].read_bytes() + b"REMARK changed reference\n")
    elif damage == "frozen_reference":
        path = Path(contract["frozen_metric_reference"]["path"])
        path.write_bytes(path.read_bytes() + b"REMARK corrupted frozen reference\n")
    elif damage == "missing_design_binding":
        contract.pop("frozen_parent")
    elif damage == "missing_reference_binding":
        contract.pop("frozen_metric_reference")
    else:
        contract["frozen_metric_reference"] = deepcopy(contract["frozen_parent"])
    with pytest.raises((ValueError, OSError), match=(
            "Execution parent changed since planning" if damage == "archive_row" else None)):
        runtime.validate_parent(adapter, candidate)


@pytest.mark.parametrize("damage", ["report", "measured_input", "metric_reference"])
def test_measured_parent_report_and_input_reference_hashes_remain_required(campaign, tmp_path, damage):
    adapter, _, _, candidate, paths, _ = parent_case(campaign, tmp_path,
        measured=True, different_reference=True)
    assert runtime.validate_parent(adapter, candidate)[1] == "parent-case"
    path = paths[{"report": "report", "measured_input": "design", "metric_reference": "reference"}[damage]]
    path.write_bytes(path.read_bytes() + b"changed-after-measurement")
    with pytest.raises(ValueError, match="report|design input|reference"):
        runtime.validate_parent(adapter, candidate)


def test_de_novo_build_keeps_absent_execution_parent_without_provenance_labels(campaign, monkeypatch):
    adapter, evidence, card, _ = compiled(campaign)
    capabilities = deepcopy(evidence.task_context["capabilities"])
    generator = {**capabilities["proteinmpnn_redesign"], "requires_parent_pdb": False}
    # A declared generator-capability fixture exercises the common Build branch;
    # no native method is launched or inferred to support parent-free redesign.
    monkeypatch.setattr(runtime, "capabilities", lambda _: {"fixture_generator": generator})
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    card = replace(card, proposals=[{"method_family": "fixture_generator", "config_delta": {"num_sequences": 2}}],
                   comparison_refs=[])
    [candidate], rejected = campaign_contract.build_with_rejections([card], evidence)
    assert rejected == [] and set(candidate.intent_contract) == BINDINGS
    assert candidate.parent_result_id is None and candidate.intent_contract["execution_parent_ref"] is None
    assert candidate.intent_contract["frozen_parent"] is None
    assert candidate.intent_contract["frozen_metric_reference"] is None
    assert runtime.validate_parent(adapter, candidate) is None


@pytest.mark.parametrize("label", sorted(LABELS))
def test_label_only_change_after_approval_still_blocks_dispatch(campaign, tmp_path, monkeypatch, label):
    adapter, evidence, _, candidate = compiled(adaptive_checked_campaign(campaign, tmp_path, monkeypatch))
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate],
        decision_id="label-free-approval", selected_launches=[launch(candidate)])
    approved = deepcopy(adapter.ledger.read()["batches"][candidate.candidate_id]["approved_candidate"])
    approved_candidate = _reconstruct(ActionCandidate, approved)
    assert runtime.validate_parent(adapter, approved_candidate)[1] == approved_candidate.parent_result_id
    tampered = replace(approved_candidate,
        intent_contract={**approved_candidate.intent_contract, label: "added-after-approval"})
    changed = to_jsonable(tampered)
    assert changed["intent_contract"].pop(label) == "added-after-approval"
    assert changed == approved  # The test changes only the added label, never a lease/config/input.
    calls = []
    with pytest.raises(PermanentDispatchSkip, match="dispatch_validation_failed"):
        adapter.guarded_dispatch(tampered, lambda: calls.append("worker-started"))
    assert calls == []
    assert adapter.ledger.read()["batches"][candidate.candidate_id]["approved_candidate"] == approved
