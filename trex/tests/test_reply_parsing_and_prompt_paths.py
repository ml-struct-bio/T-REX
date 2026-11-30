"""Reply parsing, prompt reference paths and Complexa ceiling notes under real campaign inputs."""

import json
from unittest.mock import Mock

import pytest

from trex import planner, supervisor
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.campaign.runtime.timeouts import HARD_CEILING_S
from trex.capability_registry import default_registry
from trex.llm.base import LLMResponse
from trex.tests.fixtures.reference_call_paths import _supervisor_case
from trex.tests.fixtures.supervisor_duplicate_priority import _dec


@pytest.mark.parametrize("extract", [planner._extract_json, supervisor._extract_json])
@pytest.mark.parametrize("fenced", [False, True])
def test_invalid_outer_json_cannot_be_replaced_by_a_nested_object(extract, fenced, monkeypatch):
    # A reply that closes config_delta_suggestions with ] instead of } is invalid;
    # the scanner must not return an inner mode_affinity as the reply. This holds for
    # campaign profiles; the public path keeps the original first-parseable-object extractor.
    monkeypatch.setenv("TREX_CAMPAIGN_GOAL_PROFILE", "target_frame_campaign")
    raw = ('{"abstain": false, "cards": [{'
           '"mode_affinity": {"exploit": 0.5, "rescue": 0.3, "explore": 0.2},'
           '"config_delta_suggestions": {"complexa_beam": {"nsteps": 400}]'
           '}]}')
    if fenced:
        raw = "```json\n" + raw + "\n```"
    assert extract(raw) is None


@pytest.mark.parametrize("ref,valid", [
    ("candidate_a.recorded_setup_history.row.strict_quality_p25", True),
    ("candidate_a.recorded_setup_history.row", True),
    ("candidate_a.recorded_setup_history.row.absent", False),
    ("candidate_missing.recorded_setup_history.row", False),
])
def test_exact_candidate_id_path_is_checked_against_actual_prompt(monkeypatch, ref, valid, campaign):
    ev, h, c = _supervisor_case(campaign)
    raw = json.dumps({"abstain": False, "confidence": 0.7, "rationale": "r",
                     "mode_mixture": {"exploit": 1.0, "rescue": 0.0, "explore": 0.0},
                     "candidate_decisions": [{**_dec(c.candidate_id, "exploit", 1),
                                              "evidence_refs": [ref]}], 'actions': []})
    client = Mock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: client)
    result = supervisor.call_supervisor(ev, [h], [c])
    assert result.valid is valid, result.fail_reason
    assert result.raw_text == raw
    if valid:
        assert result.candidate_decisions[0].evidence_refs == [
            ref.replace("candidate_a.", "candidates[0].", 1)]




@pytest.mark.parametrize("family", ["complexa_beam", "complexa_fk_steering",
                                   "complexa_best_of_n", "complexa_mcts"])
def test_complexa_notes_expose_actual_ceiling_and_unpriced_refinement(family, monkeypatch):
    monkeypatch.delenv("TREX_COMPLEXA_REFINEMENT_EXTENSION", raising=False)
    monkeypatch.delenv("TREX_ADAPTIVE_TIMEOUT", raising=False)
    notes = default_registry().get(family).notes
    assert f"{HARD_CEILING_S[family]} seconds" in notes
    assert "excludes AF2 sequence-refinement cost" in notes
    # The original public hard ceiling applies unless the extension is opted in.
    assert "completed-refinement markers advance" not in notes
    monkeypatch.setenv("TREX_COMPLEXA_REFINEMENT_EXTENSION", "1")
    notes = default_registry().get(family).notes
    assert "completed-refinement markers advance" in notes
