"""Card identity (id and tick only), campaign scope and historical replay."""

from trex.tests.fixtures.archive_views import active_hypotheses
from trex.tests.fixtures.campaign_control import bridge
from dataclasses import fields, replace
import json
from pathlib import Path
import pytest
from trex import campaign_contract, planner, schemas
from trex.archive import Archive
from trex.identity import digest
from trex.schemas import HypothesisCard, to_jsonable
from trex.tests.fixtures.campaign_control import campaign, card
META = {'target_id', 'card_profile', 'reference_origin'}
NARRATIVE = {'description', 'claim', 'rationale', 'reasoning_trace', 'decision_question', 'expected_information', 'outcomes'}
LIFECYCLE = {'descendants_evaluated', 'preserve_constraints', 'question_status', 'support_points', 'contradiction_points', 'mode_affinity', 'assessment_history', 'status', 'last_evaluated_tick', 'predicted_metric_changes', 'ttl_ticks'}
PROPOSAL_FIELDS = {'proposals', 'recommended_action_families', 'config_delta_suggestions', 'execution_parent_ref', 'no_comparison_reason'}

def materialize(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    return planner._materialize_cards({'cards': [{'description': 'Compare the proposed sequence with measured evidence. Compare the retained output before selecting the next route.', 'intent': 'evidence_acquisition', 'evidence_refs': ['evidence'], 'proposals': [{'method_family': 'proteinmpnn_redesign', 'config_delta': {}}]}]}, target_id='target-A', tick_id=1)[0]

def test_new_schema_has_only_id_and_tick_from_part1(monkeypatch):
    h = materialize(monkeypatch)
    assert not META & {f.name for f in fields(HypothesisCard)}
    assert not META & set(to_jsonable(h))
    assert h.hypothesis_id and h.tick_created == 1

def test_campaign_profile_need_not_be_echoed_by_planner(campaign):
    (adapter, evidence) = campaign
    value = card(evidence)
    obj = {'abstain': False, 'confidence': 0.4, 'cards': [value], 'rationale': 'measure retained pose'}
    assert planner._validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    h = planner._materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    assert not META & set(to_jsonable(h))
    candidates = campaign_contract.build_candidates([h], evidence)
    assert candidates and candidates[0].parent_result_id

def test_bound_archives_and_restart_do_not_guess_target(monkeypatch, tmp_path):
    h = materialize(monkeypatch)
    for target in ('target-A', 'target-B'):
        a = Archive(tmp_path / target, target_id=target)
        a.append(h)
        assert active_hypotheses(a, target_id=target) == [h]
        assert not active_hypotheses(a, target_id='other')
        assert active_hypotheses(Archive(a.root, target_id=target), target_id=target) == [h]
        with pytest.raises(ValueError, match='target'):
            a.bind_target('other')
    with pytest.raises(ValueError, match='target'):
        Archive(tmp_path / 'unknown').append(h)
    with pytest.raises(ValueError, match='target'):
        active_hypotheses(Archive(tmp_path / 'target-A'), target_id='target-A')

def test_existing_campaign_target_is_the_restart_owner(monkeypatch, tmp_path):
    h = materialize(monkeypatch)
    (tmp_path / 'target_constraint.json').write_text(json.dumps({'target_id': 'target-A'}))
    a = Archive(tmp_path / 'archive')
    a.append(h)
    assert active_hypotheses(a, target_id='target-A') == [h]
    assert not active_hypotheses(a, target_id='target-B')
    with pytest.raises(ValueError, match='target'):
        Archive(a.root, target_id='target-B')

def test_wrong_echoed_profile_remains_invalid(campaign):
    (adapter, evidence) = campaign
    value = card(evidence)
    value['card_profile'] = 'another_contract'
    obj = {'abstain': False, 'confidence': 0.4, 'cards': [value], 'rationale': 'observe'}
    (ok, reason) = planner._validate_schema(obj, allowed_evidence_refs={'evidence'})
    assert not ok and 'profile' in reason

def test_dispatch_keeps_frozen_parent_validation_without_card_profile(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from trex import controller
    from trex.execution import campaign_runtime
    candidate = SimpleNamespace(intent_contract={'execution_parent_ref': {'local_id': 'r'}, 'snapshot_id': 'snapshot'}, parent_result_id='r')
    adapter = object()
    archive = object()
    expected = (tmp_path / 'parent.pdb', 'r')
    monkeypatch.setattr(controller, 'active_tranches', lambda a: adapter)
    seen = []

    def validate(a, c):
        seen.append((a, c))
        return expected
    monkeypatch.setattr(campaign_runtime, 'validate_parent', validate)
    assert controller._resolve_parent_artifact(archive, candidate) == expected
    assert seen == [(adapter, candidate)]
    monkeypatch.setattr(controller, 'active_tranches', lambda a: None)
    with pytest.raises(ValueError, match='active tranche'):
        controller._resolve_parent_artifact(archive, candidate)

def test_materialized_card_archives_replays_and_builds_candidates(campaign):
    from trex.record_reconstruction import _reconstruct
    (adapter, evidence) = campaign
    value = card(evidence)
    h = planner._materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1)[0]
    adapter.archive.append(h)
    restored = list(Archive(adapter.archive.root, target_id=evidence.target_id).iter_records(HypothesisCard))[-1]
    assert to_jsonable(restored) == to_jsonable(h)
    assert not META & set(to_jsonable(restored))
    assert campaign_contract.build_candidates([restored], evidence)
    partial = {**to_jsonable(restored), 'card_profile': campaign_contract.CARD_PROFILE}
    with pytest.raises(ValueError):
        _reconstruct(HypothesisCard, partial)
