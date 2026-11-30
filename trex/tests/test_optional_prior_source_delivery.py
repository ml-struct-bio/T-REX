"""Optional source links survive actual role transport without changing raw facts.

Sources and providers are synthetic. Archive, prompt and packing consumers are
real; this does not qualify a native target or establish the truth of a claim.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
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
from trex.tests.fixtures.goal_description_delivery import _static_sent
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.unified_target_delivery import _force_stage


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Optional prior-source tests must not call the network")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _authored_case(case):
    claims = [
        {"id": "scope", "scope": "model_scope", "text": "The synthetic prepared target contains one chain."},
        {"id": "interpretation", "scope": "hypothesis", "text": "The supplied interface explanation is a hypothesis."},
        {"id": "reference", "scope": "reference", "text": "This statement retains its authored scope even without a citation."},
    ]
    shared = {
        "url": "https://example.invalid/shared-reference",
        "title": "Synthetic source metadata preserved through packing. " * 12,
        "doi": "10.0000/synthetic-reference",
        "extra": {"nullable": None, "reviewed": False, "pages": [1, 2, 3]},
    }
    catalog = {"shared": shared}
    references = [[], [], []]
    if case == "absent":
        source_fields = {}
    elif case == "blank":
        source_fields = {"sources": " \t "}
        for claim, blank in zip(claims, (None, " \t ", [None, "", " "])):
            claim["source_ids"] = blank
    elif case == "scalar":
        source_fields = {"sources": catalog}
        claims[0]["source_ids"] = "shared"
        claims[1]["source_ids"] = " shared "
        references = [["shared"], ["shared"], []]
    elif case == "list":
        catalog["second"] = {"url": "https://example.invalid/second", "title": "Second reviewed source"}
        source_fields = {"sources": catalog}
        claims[0]["source_ids"] = ["shared", "", None, "shared", "second"]
        claims[1]["source_ids"] = ["second", "shared", " "]
        claims[2]["source_ids"] = []
        references = [["shared", "second"], ["second", "shared"], []]
    else:
        raise AssertionError(case)
    expected_claims = []
    for claim, refs in zip(claims, references):
        expected = {key: deepcopy(value) for key, value in claim.items() if key != "source_ids"}
        if refs:
            expected["source_ids"] = refs
        expected_claims.append(expected)
    expected_sources = deepcopy(catalog) if case in {"scalar", "list"} else None
    return {**source_fields, "claims": claims}, expected_claims, expected_sources


def _prepared(campaign, target_campaign, monkeypatch, case, legacy=False):
    adapter, evidence = campaign
    definition = target_campaign(adapter.target.target_id)
    source_path = definition.parent / "context.json"
    source = json.loads(source_path.read_text())
    source.pop("sources", None)
    fields, expected_claims, expected_sources = _authored_case(case)
    source.update(fields)
    source_path.write_text(json.dumps(source))
    source_bytes = source_path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", source_sha)
    evidence = replace(evidence, tick_id="optional_prior_source_fixture", task_context={})
    context = runtime.project(adapter, evidence, slots=2)
    if legacy:
        # Simulate an old RAW archive before canonical list/empty normalization.
        # Only this test snapshot is changed; current authored bytes stay intact.
        context["reviewed_priors"].update(deepcopy(fields))
        if "sources" not in fields:
            context["reviewed_priors"].pop("sources", None)
        context["context_sha256"] = digest({key: value for key, value in context.items()
                                            if key != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    return adapter, evidence, expected_claims, expected_sources, source_path, source_bytes, source_sha


def _entry_count(value, source_id, entry):
    if isinstance(value, dict):
        return sum(int(key == source_id and item == entry) + _entry_count(item, source_id, entry)
                   for key, item in value.items())
    if isinstance(value, list):
        return sum(_entry_count(item, source_id, entry) for item in value)
    return 0


def _assert_prior(prior, expected_claims, expected_sources, source_sha):
    assert prior["sha256"] == source_sha
    assert prior["claims"] == expected_claims
    if expected_sources is None:
        assert "sources" not in prior
        assert all("source_ids" not in claim for claim in prior["claims"])
    else:
        assert prior["sources"] == expected_sources
        for claim in prior["claims"]:
            if "source_ids" in claim:
                assert claim["source_ids"]
                assert all(sid in prior["sources"] for sid in claim["source_ids"])
    assert all(claim.get("source_ids") is None or isinstance(claim["source_ids"], list)
               for claim in prior["claims"])


@pytest.mark.parametrize("case,legacy", [
    ("absent", False), ("blank", False), ("scalar", False), ("list", False),
    ("blank", True), ("list", True),
], ids=["absent", "blank", "scalar", "list", "legacy-blank", "legacy-list"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("stage", ["full", "core", "emergency"])
def test_optional_sources_reach_actual_provider_once_with_original_scope_and_text(
        campaign, bridge, target_campaign, monkeypatch, tmp_path, case, legacy, role, stage):
    (adapter, evidence, expected_claims, expected_sources,
     source_path, source_bytes, source_sha) = _prepared(
        campaign, target_campaign, monkeypatch, case, legacy)
    original = deepcopy(evidence.task_context)
    config_before = deepcopy(adapter.config)
    adapter.archive.append(evidence)
    archive_path = adapter.archive.root / "evidence_summaries.jsonl"
    archive_bytes = archive_path.read_bytes()
    restored = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == evidence.tick_id)
    module = planner if role == "planner" else supervisor
    _force_stage(monkeypatch, module, role, stage)
    sent, audit, _ = _call_role(role, restored, monkeypatch, tmp_path)
    static = _static_sent(audit)
    body_prior = sent["task_context"]["reviewed_priors"]
    static_prior = static.get("task_context", {}).get("reviewed_priors", {})
    if body_prior.get("in_system_prompt"):
        final = static_prior
        assert "claims" not in body_prior and "sources" not in body_prior
    else:
        final = body_prior
        assert not static_prior
    _assert_prior(final, expected_claims, expected_sources, source_sha)
    if expected_sources:
        for sid, entry in expected_sources.items():
            assert _entry_count(sent, sid, entry) + _entry_count(static, sid, entry) == 1
    else:
        assert "sources" not in body_prior and "sources" not in static_prior
    raw_claims = json.loads(source_bytes)["claims"]
    for raw, shown in zip(raw_claims, final["claims"]):
        assert shown["scope"] == raw["scope"] and shown["text"] == raw["text"]
    if stage == "emergency":
        assert sent["task_context"]["presentation"]["emergency"]
    assert sent["task_context"]["context_sha256"] == original["context_sha256"]
    assert campaign_contract.shared_context(restored) == original
    assert restored.task_context == original
    assert archive_path.read_bytes() == archive_bytes
    assert adapter.config == config_before
    assert source_path.read_bytes() == source_bytes
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == source_sha
    assert packing.request_bytes(audit["system"], audit["messages"][0]["content"]) <= 270000


@pytest.mark.parametrize("case", ["blank", "list"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("boundary", ["fresh", "core"])
def test_old_prebuilt_prior_normalizes_at_packing_and_core_without_source_loss(
        campaign, target_campaign, monkeypatch, case, role, boundary):
    (_, evidence, expected_claims, expected_sources,
     source_path, source_bytes, source_sha) = _prepared(
        campaign, target_campaign, monkeypatch, case, True)
    module = planner if role == "planner" else supervisor
    body = json.loads(module.build_user_prompt(evidence, [], []))
    raw_prior = deepcopy(evidence.task_context["reviewed_priors"])
    body["task_context"]["reviewed_priors"] = deepcopy(raw_prior)
    original = deepcopy(body)
    if boundary == "fresh":
        state = packing._fresh(body, "Offline source fixture", role=role)
        view = json.loads(packing.effective_payload(state))["task_context"]
    else:
        view = core_view(body["task_context"], supervisor=role == "supervisor")
    _assert_prior(view["reviewed_priors"], expected_claims, expected_sources, source_sha)
    assert body == original
    assert evidence.task_context["reviewed_priors"] == raw_prior
    assert source_path.read_bytes() == source_bytes
