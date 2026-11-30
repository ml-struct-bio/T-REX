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
from trex.tests.fixtures.lookup_dialogue import reply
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


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("source_path", ["native", "evaluation", "expanded_evaluation"])
@pytest.mark.parametrize("aliases", [False, True])
def test_shared_diagnostics_guidance_and_lookup_reach_both_roles(
        campaign, target_campaign, monkeypatch, role, source_path, aliases):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    assert "proton_diagnostics_lookup" not in campaign_contract.prompt_context(
        replace(evidence, task_context=runtime.project(adapter, evidence)))["presentation"]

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
    module = planner if role == "planner" else supervisor
    if source_path == "expanded_evaluation":
        original_prompt = module.build_user_prompt
        def omit_pointer(*args, **kwargs):
            body = json.loads(original_prompt(*args, **kwargs))
            for row in body["task_context"].get("input_rows", []):
                if row["ref"] == evaluation_ref.to_dict():
                    row["bins"].pop("proton_native_diagnostics_ref", None)
            return json.dumps(body)
        monkeypatch.setattr(module, "build_user_prompt", omit_pointer)
    result_path = adapter.archive.root / "result_records.jsonl"
    original_archive = result_path.read_bytes()
    prompt = campaign_contract.prompt_context(evidence)
    guidance = prompt["presentation"]["proton_diagnostics_lookup"]
    assert "artifacts.proton_native_diagnostics_json" in guidance
    assert "bins.proton_native_diagnostics_ref" in guidance
    assert core_view(prompt, supervisor=role == "supervisor")["presentation"]["proton_diagnostics_lookup"] == guidance

    decision = {"abstain": True, "confidence": .7, "rationale": "Offline lookup fixture"}
    if role == "planner":
        decision = planner_reply(**decision)
    else:
        decision.update(mode_mixture={"exploit": 0, "rescue": 0, "explore": 1},
                        candidate_decisions=[], actions=[])

    def respond(messages, **kwargs):
        sent = json.loads(messages[0]["content"])
        assert sent["task_context"]["presentation"]["proton_diagnostics_lookup"] == guidance
        def answer(obj):
            return reply({**obj, **({"reference_view_id": sent["reference_transport"]["reference_view_id"]}
                                    if aliases else {})})
        def lookup(ref):
            return answer({"snapshot_id": context["snapshot_id"], "needs_context_refs": [ref],
                           "rationale": "Read the original diagnostics before deciding"})
        expansions = sent.get("context_expansions") or []
        native_details = [item for item in expansions if item["ref"] == wire_ref(native_ref)]
        if native_details:
            [expanded] = native_details
            found = json.loads(expanded["row"]["artifacts"]["proton_native_diagnostics_json"])
            assert all(found[key] == value for key, value in details.items())
            return answer(decision)
        evaluation_details = [item for item in expansions if item["ref"] == wire_ref(evaluation_ref)]
        if evaluation_details:
            assert source_path == "expanded_evaluation"
            selected = evaluation_details[0]["row"]
        else:
            wanted = native_ref if source_path == "native" else evaluation_ref
            selected = next(row for row in sent["task_context"]["input_rows"] if row["ref"] == wire_ref(wanted))
            if source_path == "expanded_evaluation":
                assert "proton_native_diagnostics_ref" not in selected["bins"]
                return lookup(selected["ref"])
        if source_path == "native":
            ref = selected["ref"]
        else:
            pointer = selected["bins"]["proton_native_diagnostics_ref"]
            ref = pointer if aliases else json.loads(pointer)
        assert ref == wire_ref(native_ref)
        assert "proton_native_diagnostics" not in selected["bins"]
        assert "token_sequence" not in json.dumps(sent)
        assert json.dumps(sent).count(guidance) == 1
        return lookup(ref)

    client = Mock()
    client.chat.side_effect = respond
    resolver = partial(runtime.resolve_context_refs, adapter, context)
    monkeypatch.setattr(planner if role == "planner" else supervisor, "create_client",
                        lambda *args, **kwargs: client)
    if role == "planner":
        output = planner.call_planner(evidence, [], [], tick_id_int=2, context_resolver=resolver)
    else:
        output = supervisor.call_supervisor(evidence, [], [], context_resolver=resolver)
    assert output.valid, output.fail_reason
    assert client.chat.call_count == (3 if source_path == "expanded_evaluation" else 2)
    assert result_path.read_bytes() == original_archive
