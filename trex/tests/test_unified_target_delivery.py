"""Unified target facts survive real role transport and strong packing.

Long constraints are synthetic presentation fixtures. Native methods, biological
outcomes and provider reasoning are not qualified by these tests.
"""
from copy import deepcopy
from dataclasses import replace
import json
import socket
from unittest.mock import MagicMock

import pytest

from trex import campaign_contract, campaign_entry as ce, planner, supervisor
from trex.archive import Archive
from trex.decision_context import core_view
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.failure_execution_feedback import _call_role
from trex.tests.fixtures.target_neutral_campaign import target_campaign


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Target presentation tests must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _prepared(campaign, target_campaign):
    adapter, evidence = campaign
    target_campaign(adapter.target.target_id)
    # Deliberately exceed a 400-byte presentation threshold in every
    # structural collection; these are not native-ready target coordinates.
    adapter.target = replace(
        adapter.target, hotspots=[f"A{i}" for i in range(1, 91)],
        forbidden_surfaces=[f"fixture_surface_{i}" for i in range(40)],
        assay_geometry="Synthetic assay geometry remains explicit.",
        developability_filters={
            "named_limits": {f"fixture_limit_{i}": i / 10 for i in range(50)},
            "nullable": None, "allow_cys": False},
        panel_size_K=12)
    evidence = replace(evidence, tick_id="unified_target_fixture", task_context={})
    context = runtime.project(adapter, evidence, slots=2)
    evidence = replace(evidence, task_context=context)
    return adapter, evidence


def _assert_target(body, constraint, profile):
    context = body["task_context"]
    assert "generation_conditioning" not in context
    target = context["target"]
    assert "target_constraint" not in target and "target_chains" not in target
    assert target["chain_ids"] == constraint["chain_ids"]
    for key, value in constraint.items():
        assert target[key] == value, key
    assert target["target_constraint_sha256"] == digest(constraint)
    assert target["target_constraint_sha256"] != digest(target)
    assert target["conditioning_status"] == "recorded"
    for key in ("target_id", "scope", "structure_sha256", "sequence_sha256", "mapping_sha256"):
        assert target[key] == profile[key], key
    assert "residue_mapping" not in target
    assert target["residue_mapping_count"] == len(profile["residue_mapping"])


from trex.tests.fixtures.unified_target_delivery import _force_stage  # noqa: F401


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("stage", ["full", "core", "emergency"])
def test_frozen_target_reaches_actual_provider_and_preserves_archive(
        campaign, target_campaign, monkeypatch, tmp_path, role, stage):
    adapter, evidence = _prepared(campaign, target_campaign)
    constraint, profile = to_jsonable(adapter.target), deepcopy(adapter.target_profile)
    assert all(len(json.dumps(constraint[key])) > 400
               for key in ("hotspots", "forbidden_surfaces", "developability_filters"))
    original = deepcopy(evidence.task_context)
    original_config = deepcopy(adapter.config)
    assert original["generation_conditioning"]["target_constraint"] == constraint
    assert original["target"]["target_chains"] == constraint["chain_ids"]
    adapter.archive.append(evidence)
    stored_path = adapter.archive.root / "evidence_summaries.jsonl"
    stored_bytes = stored_path.read_bytes()
    restored = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == evidence.tick_id)
    assert restored.task_context == original
    module = planner if role == "planner" else supervisor
    _force_stage(monkeypatch, module, role, stage)
    sent, audit, output = _call_role(role, restored, monkeypatch, tmp_path)
    _assert_target(sent, constraint, profile)
    if stage == "emergency":
        assert sent["task_context"]["presentation"]["emergency"]
    assert "generation_conditioning.target_constraint" not in audit["system"] + json.dumps(sent)
    assert campaign_contract.shared_context(restored) == original
    assert restored.task_context == original
    assert stored_path.read_bytes() == stored_bytes
    assert adapter.target_profile == profile
    assert to_jsonable(adapter.target) == constraint
    assert adapter.config == original_config
    assert packing.request_bytes(audit["system"], audit["messages"][0]["content"]) <= 270000


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("defect", ["target_id", "chain_ids", "target_constraint_sha256"])
def test_target_mismatch_rejected_before_provider_creation(
        campaign, target_campaign, monkeypatch, role, defect):
    _, evidence = _prepared(campaign, target_campaign)
    context = deepcopy(evidence.task_context)
    if defect == "target_id":
        context["target"]["target_id"] = "different-target"
    elif defect == "chain_ids":
        context["target"]["target_chains"] = ["Z"]
    else:
        context["generation_conditioning"]["target_constraint_sha256"] = "f" * 64
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    module = planner if role == "planner" else supervisor
    client_factory = MagicMock()
    monkeypatch.setattr(module, "create_client", client_factory)
    with pytest.raises(ValueError):
        if role == "planner":
            planner.call_planner(evidence, [], [], tick_id_int=2)
        else:
            supervisor.call_supervisor(evidence, [], [])
    client_factory.assert_not_called()
    assert evidence.task_context == context


def test_raw_snapshot_hash_is_checked_before_target_normalization(campaign, target_campaign):
    _, evidence = _prepared(campaign, target_campaign)
    context = deepcopy(evidence.task_context)
    # Only the raw sibling is changed, deliberately without restamping snapshot identity.
    context["generation_conditioning"]["target_constraint"]["hotspots"].append("Z999")
    evidence = replace(evidence, task_context=context)
    with pytest.raises(ValueError, match="context hash mismatch"):
        planner.build_user_prompt(evidence, [], [])
    assert context["generation_conditioning"]["target_constraint"]["hotspots"][-1] == "Z999"


@pytest.mark.parametrize("role", ["planner", "supervisor"])
def test_old_missing_conditioning_is_unknown_not_empty_constraints(campaign, target_campaign, role):
    adapter, evidence = _prepared(campaign, target_campaign)
    context = deepcopy(evidence.task_context)
    context.pop("generation_conditioning")
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    before = deepcopy(context)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    target = body["task_context"]["target"]
    assert target["conditioning_status"] == "unavailable"
    assert target["chain_ids"] == adapter.target_profile["target_chains"]
    assert "target_chains" not in target and "generation_conditioning" not in body["task_context"]
    for key in ("hotspots", "forbidden_surfaces", "developability_filters", "panel_size_K",
                "target_constraint_sha256"):
        assert key not in target
    assert target["structure_sha256"] == adapter.target_profile["structure_sha256"]
    assert evidence.task_context == before


def test_prepared_identity_inputs_are_unmodified_by_target_rendering(campaign, target_campaign):
    adapter, evidence = campaign
    config = target_campaign(adapter.target.target_id)
    definition = ce.load_definition(config)
    checked, profile = ce.check_target(definition), ce.build_target_profile(definition)
    constraint = to_jsonable(definition.constraint)
    paths = (config, definition.constraint_path, definition.target_pdb,
             definition.residue_map, definition.context_path)
    before_files = {str(path): path.read_bytes() for path in paths}
    profile_hash, constraint_hash = digest(profile), digest(constraint)
    context = runtime.project(adapter, evidence, slots=2)
    context["target"] = deepcopy(profile)
    context["generation_conditioning"] = {
        "target_constraint": deepcopy(constraint), "target_constraint_sha256": constraint_hash,
        "meaning": "Frozen native target input from the valid synthetic definition."}
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    original = deepcopy(context)
    for module in (planner, supervisor):
        body = json.loads(module.build_user_prompt(evidence, [], []))
        _assert_target(body, constraint, profile)
    assert ce.check_target(definition) == checked
    assert digest(ce.build_target_profile(definition)) == profile_hash
    assert digest(to_jsonable(definition.constraint)) == constraint_hash
    assert {str(path): path.read_bytes() for path in paths} == before_files
    assert evidence.task_context == original
