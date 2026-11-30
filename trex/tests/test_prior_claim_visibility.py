"""Background facts are independent of Goals/SU-only; omissions recorded in a snapshot stay explicit."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket

import pytest

from trex import campaign_contract, planner, supervisor
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.prior_claims import normalize_prior_claims
from trex.schemas import EvidenceSummary
from trex.target_context import direct_prior_view, prompt_view
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.tests.fixtures.failure_execution_feedback import _call_role
from trex.tests.fixtures.goal_description_delivery import _static_sent
from trex.tests.fixtures.target_neutral_campaign import target_campaign
from trex.tests.fixtures.unified_target_delivery import _force_stage


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Prior-claim presentation tests must remain offline")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)


def _claims():
    return [
        {"id": "construct", "scope": "specification", "source_ids": ["shared"],
         "text": "The synthetic prepared target omits glycans."},
        {"id": "ph_background", "scope": "hypothesis", "source_ids": ["shared"],
         "goal_ids": ["ph_selectivity"],
         "text": "A pH-dependent effect is a hypothesis, not an observed property."},
        {"id": "mouse_background", "scope": "reference", "source_ids": ["shared"],
         "goal_ids": ["mouse_cross_reactivity"],
         "text": "A reference construct differs between human and mouse."},
        {"id": "legacy_priority", "scope": "official_specification", "source_ids": ["shared"],
         "goal_ids": ["unselected_endpoint"],
         "text": "Assay states are fixed. Ranking: PH first. Binding remains unmeasured.",
         "legacy_priority_clauses": [" Ranking: PH first."]},
    ]


def _clean(claims):
    result = deepcopy(claims)
    for claim in result:
        for clause in claim.pop("legacy_priority_clauses", []):
            claim["text"] = claim["text"].replace(clause, "")
    return result


def _selected(claims, goals):
    ids = {g["id"] for g in goals or []}
    return [c for c in _clean(claims) if not c.get("goal_ids") or ids.intersection(c["goal_ids"])]


def _source():
    sequence = "AAAAAAAA"
    return {
        "schema": 'trex.target-context',
        "target": {"sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                   "residue_start": 1},
        "objectives": {"allocation": {"profile": "su_per_worker_gpu_hour"}},
        "claims": _claims(),
        "sources": {"shared": {"url": "https://example.invalid/reference", "title": "Synthetic prior reference",
                                "extra": {"reviewed": False, "nullable": None}}},
    }


@pytest.mark.parametrize("goals", [None, [],
    [{"id": "ph_selectivity", "description": "pH direction"}],
    [{"id": "unrelated", "description": "An unrelated endpoint"}]])
def test_new_prior_view_keeps_common_and_only_matching_goal_facts(monkeypatch, goals):
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    source = _source()
    if goals is not None:
        source["objectives"]["secondary_goals"] = goals
    before = deepcopy(source)
    sha = digest(source)
    view = prompt_view(source, sha)
    selected = {g["id"] for g in goals or []}
    assert view["claims"] == [c for c in _clean(source["claims"])
                              if not c.get("goal_ids") or selected.intersection(c["goal_ids"])]
    assert view["sources"] == source["sources"]
    assert view["sha256"] == sha
    assert "goal_claim_coverage" not in view
    assert source == before
    assert all("legacy_priority_clauses" not in claim
               for claim in view["claims"])


def test_normalizer_keeps_historical_omissions_and_never_reconstructs_missing_claims():
    source = _source()
    prior = {"sha256": "a" * 64, "claims": [source["claims"][-1]], "sources": source["sources"],
             "goal_claim_coverage": {"omitted_claim_ids": ["construct", "ph_background", "mouse_background"],
                                     "reason": "explicit goal links; historical snapshot",
                                     "legacy_priority_stripped_claim_ids": []},
             "unknown_metadata": {"unchanged": True}}
    before = deepcopy(prior)
    normalized = normalize_prior_claims(prior)
    assert normalized["claims"] == _clean(before["claims"])
    assert normalized["goal_claim_coverage"] == before["goal_claim_coverage"]
    assert normalized["sources"] == before["sources"]
    assert normalized["sha256"] == before["sha256"]
    assert normalized["unknown_metadata"] == before["unknown_metadata"]
    assert normalize_prior_claims(normalized) == normalized
    compact = direct_prior_view(prior)
    assert compact["claims"] == normalized["claims"]
    assert compact["sources"] == normalized["sources"]
    assert compact["goal_claim_coverage"] == before["goal_claim_coverage"]
    assert prior == before


def test_unmarked_requirement_words_remain_exact_without_a_prose_classifier():
    text = "Both human binding and functional activation are required. Preserve this unmarked historical text."
    prior = {"claims": [{"id": "historical", "scope": "specification", "goal_ids": ["old"], "text": text}]}
    normalized = normalize_prior_claims(prior)
    assert normalized["claims"] == [{"id": "historical", "scope": "specification", "goal_ids": ["old"], "text": text}]
    assert prior["claims"][0]["goal_ids"] == ["old"]


@pytest.mark.parametrize("clauses", [None, "Ranking", {}, [None], [""]])
def test_malformed_marked_priority_fragments_fail_clearly(clauses):
    prior = {"claims": [{"id": "bad", "scope": "reference", "text": "Original fact.",
                          "legacy_priority_clauses": clauses}]}
    before = deepcopy(prior)
    with pytest.raises(ValueError, match="Legacy priority clauses"):
        normalize_prior_claims(prior)
    assert prior == before


def test_optional_source_normalization_remains_part_of_the_shared_prior_path():
    source = _source()
    source["claims"][0]["source_ids"] = "shared"
    source["claims"][1]["source_ids"] = [None, "", "shared", "shared"]
    normalized = normalize_prior_claims(source)
    assert normalized["claims"][0]["source_ids"] == ["shared"]
    assert normalized["claims"][1]["source_ids"] == ["shared"]
    assert normalized["sources"] == source["sources"]


@pytest.mark.parametrize("value", [None, [], "historical unavailable view"])
def test_nonmapping_historical_prior_view_passes_through(value):
    assert normalize_prior_claims(value) == value


def _prepared(campaign, target_campaign, monkeypatch, setup, historical):
    adapter, evidence = campaign
    goals = ([{"id": "ph_selectivity", "description": "Retain the declared pH direction."}]
             if setup == "goals" else [])
    definition = target_campaign(adapter.target.target_id, goals=goals)
    source_path = definition.parent / "context.json"
    source = json.loads(source_path.read_text())
    fixture = _source()
    source.update(claims=fixture["claims"], sources=fixture["sources"])
    source_path.write_text(json.dumps(source))
    source_bytes = source_path.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    monkeypatch.setenv("TREX_TARGET_CONTEXT_SHA256", source_sha)
    evidence = replace(evidence, tick_id="prior_visibility_fixture", task_context={})
    context = runtime.project(adapter, evidence, slots=2)
    assert context["reviewed_priors"]["claims"] == _selected(source["claims"], goals)
    if historical:
        # An archived snapshot may lack some facts. Its omitted IDs and
        # limited contents remain authoritative for that snapshot.
        context["reviewed_priors"]["claims"] = deepcopy(source["claims"][-1:])
        context["reviewed_priors"]["goal_claim_coverage"] = {
            "omitted_claim_ids": [claim["id"] for claim in source["claims"][:-1]],
            "reason": "explicit goal links; historical snapshot",
            "legacy_priority_stripped_claim_ids": [],
        }
        context["context_sha256"] = digest({key: value for key, value in context.items()
                                            if key != "context_sha256"})
    evidence = replace(evidence, task_context=context)
    return adapter, evidence, source_path, source_bytes, source_sha


@pytest.mark.parametrize("setup", ["su_only", "goals"])
@pytest.mark.parametrize("historical", [False, True], ids=["current-full-facts", "historical-missing-facts"])
@pytest.mark.parametrize("role", ["planner", "supervisor"])
@pytest.mark.parametrize("stage", ["full", "core", "emergency"])
def test_actual_provider_preserves_available_background_across_setups_and_packing(
        campaign, bridge, target_campaign, monkeypatch, tmp_path, setup, historical, role, stage):
    adapter, evidence, source_path, source_bytes, source_sha = _prepared(
        campaign, target_campaign, monkeypatch, setup, historical)
    original = deepcopy(evidence.task_context)
    original_prior = original["reviewed_priors"]
    expected = _selected(original_prior["claims"], original["goal"]["secondary_goals"])
    adapter.archive.append(evidence)
    archive_path = adapter.archive.root / "evidence_summaries.jsonl"
    archive_bytes = archive_path.read_bytes()
    restored = next(row for row in Archive(adapter.archive.root).iter_records(EvidenceSummary)
                    if row.tick_id == evidence.tick_id)
    module = planner if role == "planner" else supervisor
    _force_stage(monkeypatch, module, role, stage)
    sent, audit, _ = _call_role(role, restored, monkeypatch, tmp_path)
    final = sent["task_context"]["reviewed_priors"]
    if final.get("in_system_prompt"):
        final = _static_sent(audit)["task_context"]["reviewed_priors"]
    assert final["claims"] == expected
    assert final.get("sources", {}) == ({"shared": original_prior["sources"]["shared"]} if expected else {})
    assert final["sha256"] == source_sha
    assert all("legacy_priority_clauses" not in claim for claim in final["claims"])
    if historical:
        assert final["goal_claim_coverage"] == original_prior["goal_claim_coverage"]
        assert final["claims"] == []
    else:
        assert "goal_claim_coverage" not in final
        assert final["claims"] == _selected(_claims(), original["goal"]["secondary_goals"])
    assert sent["task_context"]["goal"]["secondary_goals"] == original["goal"]["secondary_goals"]
    if stage == "emergency":
        assert sent["task_context"]["presentation"]["emergency"]
    assert campaign_contract.shared_context(restored) == original
    assert restored.task_context == original
    assert archive_path.read_bytes() == archive_bytes
    assert source_path.read_bytes() == source_bytes
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == source_sha


@pytest.mark.parametrize("groups", [None, ["not_registered"], ["ph_geometry", "ph_geometry"]])
def test_target_loader_rejects_invalid_explicit_diagnostic_groups_before_preparation(
        tmp_path, monkeypatch, groups):
    from trex.target_context import load_context
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    source = _source()
    source["diagnostics"] = {"enabled_groups": groups}
    path = tmp_path / "context.json"
    path.write_text(json.dumps(source))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="diagnostic group"):
        load_context(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("groups", [[], ["ph_geometry"], ["mouse_conservation"]])
def test_target_loader_keeps_explicit_diagnostic_configuration_and_raw_source_hash(
        tmp_path, monkeypatch, groups):
    from trex.target_context import load_context
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    source = _source()
    source["diagnostics"] = {"enabled_groups": groups}
    path = tmp_path / "context.json"
    path.write_text(json.dumps(source))
    original = path.read_bytes()
    loaded, sha = load_context(path)
    assert loaded == source
    assert sha == hashlib.sha256(original).hexdigest()
    assert path.read_bytes() == original


@pytest.mark.parametrize("retired_tag", [None, "", [], {}, 1, ["", {"old": "tag"}]])
def test_loader_rejects_malformed_goal_links_without_rewriting_raw_source(tmp_path, monkeypatch, retired_tag):
    from trex.target_context import load_context
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    source = _source()
    source["claims"][0]["goal_ids"] = retired_tag
    path = tmp_path / "context.json"
    path.write_text(json.dumps(source))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Claim goal_ids"):
        load_context(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("invalid_field", ["scope", "text", "source_ids"])
def test_ignored_retired_tag_does_not_weaken_remaining_claim_validation(
        tmp_path, monkeypatch, invalid_field):
    from trex.target_context import load_context
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "structural_campaign")
    source = _source()
    claim = source["claims"][0]
    claim["goal_ids"] = {"unused": [None, 1]}
    claim[invalid_field] = {
        "scope": "unsupported_scope", "text": {"not": "text"}, "source_ids": ["missing_source"]
    }[invalid_field]
    path = tmp_path / "context.json"
    path.write_text(json.dumps(source))
    original = path.read_bytes()
    with pytest.raises(ValueError):
        load_context(path)
    assert path.read_bytes() == original
