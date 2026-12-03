"""Independent native diagnostic detail stays citable without paired controls."""
import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trex import campaign_contract, planner, supervisor
from trex.decision_context import compact_row, core_view
from trex.execution import campaign_runtime as runtime
from trex.identity import EvidenceSnapshot, RecordRef, digest
from trex.reference_transport import AliasDialogue, PROFILE
from trex.proton.adapter import independent_diagnostics
from trex.schemas import ResultRecord, to_jsonable
from trex.tests.fixtures.role_dialogue import reply
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.planner_reply import planner_reply


def test_independent_native_detail_survives_existing_snapshot_lookup():
    receipt = {"design_key": digest("one output"), "lambda": .3, "solver_seed": 0,
        "token_sequence": ["ALA", "HIS-P"],
        "noncenter_acid_state_tokens": {"count": 1, "positions": [{"binder_position": 1, "token": "HIS-P"}]},
        "canonical_edits": [{"binder_position": 1, "from": "A", "to": "H"}],
        "canonical_edit_count": 1, "canonical_edit_cap": 20,
        "normalization_spread": {"stability_axis": "informative", "selective_axis": "uninformative_floored"}}
    bins, artifacts = independent_diagnostics(receipt)
    source = {"metrics": {}, "bins": bins, "artifacts": artifacts}
    ref = RecordRef("6c80c717-c426-4289-9001-38eb0371b47e", "result", "independent", digest(source))
    snapshot = EvidenceSnapshot([(ref, source)])
    detail = json.loads(snapshot.resolve(ref)["artifacts"]["proton_native_diagnostics_json"])
    assert all(detail[key] == value for key, value in receipt.items())
    shown = compact_row({"ref": ref.to_dict(), "family": "proton_pottsmpnn_redesign", **source},
                        "review", ph_gaps=False)
    assert shown["bins"]["proton_canonical_edit_count"] == "1"
    assert shown["bins"]["proton_noncenter_acid_state_count"] == "1"
    assert shown["bins"]["proton_normalization_selective_axis"] == "uninformative_floored"
    assert "proton_native_diagnostics" not in bins and "proton_native_diagnostics" not in shown["bins"]
    assert "token_sequence" not in json.dumps(shown)
    changed = {**source, "artifacts": {"proton_native_diagnostics_json": "{}"}}
    with pytest.raises(ValueError, match="hash"):
        EvidenceSnapshot([(ref, changed)])


def test_missing_optional_diagnostics_are_not_invented():
    bins, artifacts = independent_diagnostics({"design_key": digest("legacy")})
    assert "proton_noncenter_acid_state_count" not in bins
    assert "token_sequence" not in json.loads(artifacts["proton_native_diagnostics_json"])


def test_canonical_L_compact_row_points_to_exact_native_diagnostics(tmp_path):
    from trex.archive import Archive
    from trex.execution.tranche_controller import TrancheController

    bins, artifacts = independent_diagnostics({"canonical_edit_count": 3, "token_sequence": ["HIS-P"]})
    native = ResultRecord("native", ["generation"], "target", "proton_pottsmpnn_redesign",
                          {},   0., "ok", bins, artifacts)
    archive = Archive(tmp_path / "archive")
    archive.append(native)
    body = to_jsonable(native)
    ref = RecordRef("6c80c717-c426-4289-9001-38eb0371b47e", "result", "native", digest(body))
    state = {"obligations": {"L": {"source_ref": ref.to_dict(), "molecule_key": digest("fixture")}}}
    adapter = SimpleNamespace(origin=ref.archive_id, archive=archive, ledger=SimpleNamespace(read=lambda: state),
        _verified_evaluation=lambda *args: (digest("AF2 fixture"),
            {"plddt": .92, "i_pae": .2, "binder_scrmsd_ca": 1.}))
    L = ResultRecord("L", ["evaluation"], "target", "structure_refilter",
        {"pLDDT": 92., "iPAE": .2, "binder_scRMSD": 1.},   0., "ok", {"evaluation_status": "complete"})
    result = TrancheController.annotate_result(adapter, L,
        SimpleNamespace(config_delta={"tranche_obligation_id": "L"}), tmp_path)
    assert result.bins["evaluation_status"] == "complete"
    assert "proton_native_diagnostics" not in result.bins
    shown = compact_row({"ref": {}, "family": result.method_family, "bins": result.bins}, "review", ph_gaps=False)
    pointer = RecordRef(**json.loads(shown["bins"]["proton_native_diagnostics_ref"]))
    resolved = EvidenceSnapshot([(ref, body)]).resolve(pointer)
    assert shown["bins"]["proton_canonical_edit_count"] == "3"
    assert json.loads(resolved["artifacts"]["proton_native_diagnostics_json"])["token_sequence"] == ["HIS-P"]


# REWRITE alternative of (4)-44: what of the native diagnostics reaches each role in its one input.
# The removed proton_diagnostics_lookup guidance has no replacement text; the detail JSON stays in the
# frozen snapshot row and the role sees the compact bins and the exact pointer.
@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("source_path", ["native", "evaluation"])
@pytest.mark.parametrize("aliases", [False, True])
def test_native_diagnostics_bins_and_pointer_reach_both_roles(
        campaign, target_campaign, monkeypatch, role, source_path, aliases):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    details = {"canonical_edit_count": 1, "token_sequence": ["ALA"]}
    bins, artifacts = independent_diagnostics(details)
    native = ResultRecord("proton-detail", ["proton-job"], adapter.target.target_id,
                          "proton_pottsmpnn_redesign", {}, 0., "ok", bins, artifacts)
    adapter.archive.append(native)
    native_ref = RecordRef(adapter.origin, "result", native.result_id, digest(to_jsonable(native)))
    evaluation = ResultRecord("proton-evaluation", ["eval-job"], adapter.target.target_id,
                              "structure_refilter", {}, 0., "ok",
                              {"proton_native_diagnostics_ref": json.dumps(native_ref.to_dict())})
    adapter.archive.append(evaluation)
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    if aliases:
        context = dict(evidence.task_context, reference_profile=PROFILE)
        context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
        evidence = replace(evidence, task_context=context)
    context = evidence.task_context
    mapping = AliasDialogue(context, role).by_ref if aliases else {}
    evaluation_ref = RecordRef(adapter.origin, "result", evaluation.result_id, digest(to_jsonable(evaluation)))
    def wire_ref(ref):
        return mapping[digest(ref.to_dict())] if aliases else ref.to_dict()
    result_path = adapter.archive.root / "result_records.jsonl"
    original_archive = result_path.read_bytes()
    assert "proton_diagnostics_lookup" not in campaign_contract.prompt_context(evidence)["presentation"]
    # The exact detail is in the frozen snapshot row the pointer names.
    frozen = runtime.load_snapshot(adapter, context["snapshot_id"]).resolve(native_ref)
    found = json.loads(frozen["artifacts"]["proton_native_diagnostics_json"])
    assert all(found[key] == value for key, value in details.items())
    decision = {"abstain": True, "confidence": .7, "rationale": "Offline diagnostics fixture"}
    if role == "planner":
        decision = planner_reply(**decision)
    else:
        decision.update(mode_mixture={"exploit": 0, "rescue": 0, "explore": 1},
                        candidate_decisions=[], actions=[])
    seen = []
    def respond(messages, **kwargs):
        sent = json.loads(messages[0]["content"])
        seen.append(sent)
        return reply({**decision, **({"reference_view_id": sent["reference_transport"]["reference_view_id"]}
                                     if aliases else {})})
    client = Mock()
    client.chat.side_effect = respond
    monkeypatch.setattr(planner if role == "planner" else supervisor, "create_client",
                        lambda *args, **kwargs: client)
    if role == "planner":
        output = planner.call_planner(evidence, [], [], tick_id_int=2)
    else:
        output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    sent, = seen
    assert "proton_diagnostics_lookup" not in json.dumps(sent)
    wanted = native_ref if source_path == "native" else evaluation_ref
    selected = next(row for row in sent["task_context"]["input_rows"] if row["ref"] == wire_ref(wanted))
    if source_path == "native":
        assert selected["bins"]["proton_canonical_edit_count"] == "1"
    else:
        pointer = selected["bins"]["proton_native_diagnostics_ref"]
        assert (pointer if aliases else json.loads(pointer)) == wire_ref(native_ref)
    assert "proton_native_diagnostics" not in selected["bins"]
    assert "token_sequence" not in json.dumps(sent)
    assert result_path.read_bytes() == original_archive
