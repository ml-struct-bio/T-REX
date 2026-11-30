"""One goal description reaches both providers without rewriting source records.

Providers and targets are fixtures. The real projection, archive reread, prompt
builders and packing paths run on the CPU qualification job; these tests make no
claim about a native tool, model reasoning or biological endpoint satisfaction.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import socket

import pytest

from trex import campaign_contract, planner, supervisor

from trex.archive import Archive
from trex.decision_context import core_view
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import context_packing as packing
from trex.schemas import EvidenceSummary
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.failure_execution_feedback import _call_role
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.unified_target_delivery import _force_stage


RETIRED = {"required_evidence", "required_for_biological_success"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Goal description tests must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _goals():
    return [
        {"id": "ph_selectivity",
         "description": "The same binder should retain binding at pH 7.4 and weaken binding at pH 6.0 on the stated construct.",
         "criteria": {"min_off_on_KD_ratio": 10, "declared_conditions": {"on": 7.4, "off": 6.0}},
         "tools": ["arcrefine", "proton_pottsmpnn_redesign"],
         },
        {"id": "cross_species_binding",
         "description": "After the pH priority, retain same-sequence binding to both human and mouse constructs.",
         "criteria": {"max_KD_nM_each_species": 100, "extra_endpoint": None},
         "tools": ["mouse_af2_refold"],
         },
    ]


def _prepared(campaign, target_campaign, monkeypatch):
    adapter, evidence = campaign
    goals = _goals()
    definition = target_campaign(adapter.target.target_id, goals=goals)
    source_path = definition.parent / "context.json"
    source = json.loads(source_path.read_text())
    source["diagnostics"] = {"enabled_groups": ["ph_geometry", "mouse_conservation"]}
    source["sources"] = {"fixture": {"url": "https://example.invalid/target-scope"}}
    source["claims"] = [
        {"id": "scope", "scope": "model_scope", "source_ids": ["fixture"],
         "text": "The prepared reference contains one synthetic target chain."},
        {"id": "ph_hypothesis", "scope": "hypothesis", "source_ids": ["fixture"],
         "goal_ids": ["ph_selectivity"],
         "text": "The proposed pH direction remains a hypothesis for this construct."},
    ]
    source_path.write_text(json.dumps(source))
    source_bytes = source_path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", source_sha)
    evidence = replace(evidence, tick_id="goal_description_fixture", task_context={})
    context = runtime.project(adapter, evidence, slots=2)
    assert context["goal"]["secondary_goals"] == goals
    assert context["goal"]["source_sha256"] == source_sha
    expected = deepcopy(goals)
    evidence = replace(evidence, task_context=context)
    return adapter, evidence, expected, source_path, source_bytes, source_sha


def _no_retired_keys(value):
    if isinstance(value, dict):
        assert not RETIRED.intersection(value)
        for item in value.values():
            _no_retired_keys(item)
    elif isinstance(value, list):
        for item in value:
            _no_retired_keys(item)


from trex.tests.fixtures.goal_description_delivery import _static_sent  # noqa: F401


def _assert_goal(goal, original_goal, expected):
    displayed = deepcopy(original_goal)
    displayed["profile"] = (displayed["profile"])
    displayed["secondary_goals"] = deepcopy(expected)
    for item in displayed["secondary_goals"]:
        if "tools" in item:
            item["tools"] = [(tool) for tool in item["tools"]]
    scope = displayed.get("execution_scope", {})
    if "post_only_observations" in scope:
        scope["post_only_observations"] = [(pid)
                                           for pid in scope["post_only_observations"]]
    assert goal == displayed
    assert [row["id"] for row in goal["secondary_goals"]] == [row["id"] for row in expected]
    _no_retired_keys(goal)


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("stage", ["full", "core", "emergency"])
def test_actual_provider_receives_one_description_and_preserved_goal_identity(
        campaign, bridge, target_campaign, monkeypatch, tmp_path, role, stage):
    adapter, evidence, expected, source_path, source_bytes, source_sha = _prepared(
        campaign, target_campaign, monkeypatch)
    original = deepcopy(evidence.task_context)
    original_config = deepcopy(adapter.config)
    raw_goal = original["goal"]
    original_priors = original["reviewed_priors"]
    adapter.archive.append(evidence)
    archive_path = adapter.archive.root / "evidence_summaries.jsonl"
    archive_bytes = archive_path.read_bytes()
    restored = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == evidence.tick_id)
    assert restored.task_context == original
    module = planner if role == "planner" else supervisor
    _force_stage(monkeypatch, module, role, stage)
    sent, audit, output = _call_role(role, restored, monkeypatch, tmp_path)
    _assert_goal(sent["task_context"]["goal"], raw_goal, expected)
    static = _static_sent(audit)
    _no_retired_keys(sent)
    _no_retired_keys(static)
    priors = sent["task_context"]["reviewed_priors"]
    if priors.get("in_system_prompt"):
        priors = static["task_context"]["reviewed_priors"]
    assert priors["claims"] == original_priors["claims"]
    assert priors["sources"] == original_priors["sources"]
    assert priors["sha256"] == original_priors["sha256"] == source_sha
    assert sent["task_context"]["context_sha256"] == original["context_sha256"]
    if stage == "emergency":
        assert sent["task_context"]["presentation"]["emergency"]
    assert campaign_contract.shared_context(restored) == original
    assert restored.task_context == original
    assert archive_path.read_bytes() == archive_bytes
    assert adapter.config == original_config
    assert source_path.read_bytes() == source_bytes
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == source_sha
    assert json.loads(source_bytes)["objectives"]["secondary_goals"] == _goals()
    assert packing.request_bytes(audit["system"], audit["messages"][0]["content"]) <= 270000


@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("boundary", ["fresh", "core"])
def test_old_prebuilt_prompt_is_normalized_without_duplicate_evidence(
        campaign, target_campaign, monkeypatch, role, boundary):
    _, evidence, expected, source_path, source_bytes, _ = _prepared(
        campaign, target_campaign, monkeypatch)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    raw_goal = deepcopy(evidence.task_context["goal"])
    # A prebuilt prompt can reach packing/core without today's prompt_view. It
    # must receive the same normalization as a current archived-role request.
    body["task_context"]["goal"] = deepcopy(raw_goal)
    original = deepcopy(body)
    if boundary == "fresh":
        out = packing._fresh(body, "Offline fixture system", role=role)
        view = json.loads(packing.effective_payload(out))["task_context"]
    else:
        view = core_view(body["task_context"], supervisor=role == "supervisor")
    _assert_goal(view["goal"], raw_goal, expected)
    # The packer skips an already packed core; the private reducer accepts a
    # prompt view, not its own reduced local-ID representation.
    if boundary == "core":
        packed = {"task_context": deepcopy(view)}
        assert packing._core_task_context(packed) is None
        again = packed["task_context"]
    else:
        again = core_view(view, supervisor=role == "supervisor")
    _assert_goal(again["goal"], raw_goal, expected)
    assert body == original
    assert evidence.task_context["goal"] == raw_goal
    assert source_path.read_bytes() == source_bytes


def test_raw_current_goal_hash_is_verified_before_any_presentation(
        campaign, target_campaign, monkeypatch):
    _, evidence, _, source_path, source_bytes, _ = _prepared(
        campaign, target_campaign, monkeypatch)
    context = deepcopy(evidence.task_context)
    context["goal"]["secondary_goals"][0]["description"] += " Unexpected mutation."
    changed = replace(evidence, task_context=context)
    with pytest.raises(ValueError, match="context hash mismatch"):
        planner.build_user_prompt(changed, [], [])
    assert changed.task_context == context
    assert source_path.read_bytes() == source_bytes
