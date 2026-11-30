"""Compiler and execution views keep exact candidate hypothesis provenance."""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields, replace
import json
import pytest
from trex import assessment_memory, campaign_contract
from trex.candidate_hypotheses import hypothesis_ref
from trex.identity import digest
from trex.llm.context_packing import _candidates, _core_candidates, _core_hypotheses, _hypotheses, pack_request
from trex.schemas import ActionCandidate, HypothesisCard, PlannerOutput, to_jsonable
from trex.supervisor import build_user_prompt
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.candidate_hypothesis_runtime import (  # noqa: F401
    DESCRIPTION,
    assert_source_description_visible,
    compiled,
)


def test_compiler_binds_actual_card_without_storing_a_second_id_list(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    expected = hypothesis_ref(card, archive_id=adapter.origin)
    assert type(candidate) is ActionCandidate
    assert candidate.hypothesis_refs == [expected]
    assert expected.row_sha256 == digest(to_jsonable(card))
    raw = to_jsonable(candidate)
    assert raw['hypothesis_refs'] == [expected.to_dict()]
    assert 'hypothesis_ids' not in raw
    assert [source.local_id for source in candidate.hypothesis_refs] == [card.hypothesis_id]
    assert candidate.config_delta == {'num_sequences': 2}
    assert candidate.parent_result_id == 'r'
    assert candidate.intent_contract['frozen_parent']
    assert not hasattr(candidate, 'downstream_route_plan')

@pytest.mark.parametrize('form', ['full', 'packed', 'core'])
def test_supervisor_refs_and_strategy_survive_every_candidate_view(campaign, form):
    (adapter, evidence, card, candidate) = compiled(campaign)
    payload = json.loads(build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        wire = pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')
        payload = json.loads(wire['validation_payload'])
    elif form == 'core':
        _candidates(payload)
        _hypotheses(payload)
        _core_candidates(payload)
        _core_hypotheses(payload)
    row = payload['candidates'][0]
    source = payload['hypotheses'][0]
    expected = hypothesis_ref(card, archive_id=adapter.origin).to_dict()
    assert row['hypothesis_refs'] == [expected]
    assert 'hypothesis_ids' not in row
    assert source['ref'] == expected
    assert source['description'] == DESCRIPTION
    assert row['config_delta'] == candidate.config_delta
    assert row['parent_result_id'] == candidate.parent_result_id

def test_raw_current_candidate_participates_in_existing_assessment_grouping(campaign):
    (_, _, card, candidate) = compiled(campaign)
    state = {'batches': {'b': {'approved_candidate': to_jsonable(candidate), 'dispatch_state': 'claimed', 'batch_sealed': False, 'observation_ids': [], 'final_rows': []}}, 'obligations': {}}
    before = assessment_memory.evidence_signature(card, state)
    changed = deepcopy(state)
    changed['batches']['b']['dispatch_state'] = 'closed'
    assert assessment_memory.evidence_signature(card, changed) != before
