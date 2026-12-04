"""Persistent context rejection cannot masquerade as working iterative reasoning."""
import json
from dataclasses import replace

import pytest

from trex.archive import Archive
from trex.llm.context_health import ContextHealthGuard, ContextHealthStop
from trex.llm.registry import LOCAL_QWEN_MODEL
from trex.tests.fixtures.llm_auth_reliability import record


@pytest.fixture(autouse=True)
def qualified_qwen_transport(monkeypatch):
    # The stop applies to the qualified local-Qwen transport (campaign
    # profiles, explicit qwen_v1); see the public-client test below.
    monkeypatch.delenv("TREX_CAMPAIGN_GOAL_PROFILE", raising=False)
    monkeypatch.delenv("TREX_LLM_RESOLVED", raising=False)
    monkeypatch.setenv("TREX_LLM_PROFILE", "qwen_v1")


def context_record(n, role="planner", fits=False):
    return replace(record(n, "ok" if fits else "call_error", "Input context budget exceeded"),
                   model=LOCAL_QWEN_MODEL, role=role,
                   provider_usage={"context_budget": {"input_tokens": 42000 if fits else 60000,
                       "reserved_output_tokens": 16384, "max_model_len": 65536,
                       "safety_margin_tokens": 256}})


def test_repeated_overflow_stops_but_not_first_transient(tmp_path):
    archive = Archive(tmp_path)
    archive.append(context_record(0))
    guard = ContextHealthGuard(archive, LOCAL_QWEN_MODEL)
    for n in (1, 2):
        archive.append(context_record(n))
        guard.check(archive)
        guard.check(archive)  # repeated polling is not another failure
    archive.append(context_record(3))
    with pytest.raises(ContextHealthStop):
        guard.check(archive)
    event = json.loads(next(tmp_path.glob("llm_context_stop_*.json")).read_text())
    assert len(event["failed_call_ids"]) == 3
    assert event["action"] == "planning fault: retried with a doubling delay (up to 900 s); dispatch continues"
    ContextHealthGuard(archive, LOCAL_QWEN_MODEL).check(archive)  # resume ignores old calls


def test_other_role_success_does_not_hide_planner_failure(tmp_path):
    archive = Archive(tmp_path)
    guard = ContextHealthGuard(archive, LOCAL_QWEN_MODEL, threshold=2)
    for row in (context_record(1), context_record(2, "supervisor", True)):
        archive.append(row)
        guard.check(archive)
    archive.append(context_record(3))
    with pytest.raises(ContextHealthStop):
        guard.check(archive)


def test_fitting_response_resets_only_same_role(tmp_path):
    archive = Archive(tmp_path)
    guard = ContextHealthGuard(archive, LOCAL_QWEN_MODEL, threshold=2)
    for row in (context_record(1), context_record(2, fits=True), context_record(3)):
        archive.append(row)
        guard.check(archive)
    assert len(guard.failures["planner"]) == 1


def test_claude_is_not_subject_to_qwen_context_policy(tmp_path):
    archive = Archive(tmp_path)
    guard = ContextHealthGuard(archive, "claude-cli/claude-opus-5", threshold=1)
    archive.append(context_record(1))
    guard.check(archive)
    assert not list(tmp_path.glob("llm_context_stop*"))


@pytest.mark.parametrize("profile", ["", "legacy_public_qwen"])
def test_original_public_client_never_stops_the_campaign(tmp_path, monkeypatch, profile):
    # Public client: a context overflow is one failed call; the Planner falls back to
    # deterministic candidates and the campaign continues.
    monkeypatch.setenv("TREX_LLM_PROFILE", profile)
    archive = Archive(tmp_path)
    guard = ContextHealthGuard(archive, LOCAL_QWEN_MODEL, threshold=1)
    for n in range(3):
        archive.append(context_record(n))
        guard.check(archive)
    assert not guard.enabled and not list(tmp_path.glob("llm_context_stop*"))


def test_campaign_profile_keeps_the_context_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("TREX_LLM_PROFILE", "")
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    archive = Archive(tmp_path)
    guard = ContextHealthGuard(archive, LOCAL_QWEN_MODEL, threshold=1)
    archive.append(context_record(1))
    with pytest.raises(ContextHealthStop):
        guard.check(archive)
