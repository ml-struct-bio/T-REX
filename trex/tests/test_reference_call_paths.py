"""References must survive both normalization and the production role validator."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from trex import planner, supervisor
from trex.tests.fixtures.campaign_control import campaign, bridge
from trex.llm.base import LLMResponse
from trex.schemas import RouteValueSummary
from trex.tests.fixtures.campaign_evidence import case_stalled
from trex.tests.fixtures.planner_parsing import _valid_card
from trex.tests.fixtures.supervisor_duplicate_priority import _dec, _hyp_and_cand


from trex.tests.fixtures.reference_call_paths import _supervisor_case  # noqa: F401


@pytest.mark.parametrize('ref,valid', [
    ('candidates[0].recorded_setup_history.row.strict_quality_p25', True),
    ('candidate_a.recorded_setup_history.row.strict_quality_p25', True),
    # Public-profile candidate rows carry only the original candidate fields.
    ('candidates[0].method_family', True),
    ('candidates[0].capability_notes', False),
    ('hypotheses.h_candidate_a', True),
    ('hypotheses.h_missing', False),
    ('candidates[99].recorded_setup_history.row.strict_quality_p25', False),
    ('candidates[0].recorded_setup_history.row.missing', False),
    ('route::made_up', False),
])
def test_supervisor_call_accepts_existing_refs_and_rejects_invented_refs(monkeypatch, ref, valid, campaign):
    ev, h, c = _supervisor_case(campaign)
    payload = json.loads(supervisor.build_user_prompt(ev, [h], [c]).splitlines()[-1])
    assert payload['candidates'][0]['recorded_setup_history']['row']['strict_quality_p25'] == 0.4
    raw = json.dumps({'abstain': False, 'confidence': 0.7, 'rationale': 'r',
                     'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0},
                     'candidate_decisions': [{**_dec(c.candidate_id, 'exploit', 1), 'evidence_refs': [ref]}], 'actions': []})
    client = Mock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    result = supervisor.call_supervisor(ev, [h], [c])
    assert result.valid is valid, result.fail_reason
    assert result.raw_text == raw


@pytest.mark.parametrize('reference,valid',[
    ('evidence.run_su_count',True),('evidence.nonexistent',False),
    ('task_context.input_rows[99]',False),('task_context.input_rows[0].metrics',True),
    ('EvidenceSummary',True)])
def test_planner_checks_citations_against_actual_prepared_input(monkeypatch,campaign,reference,valid):
    from trex.tests.fixtures.campaign_control import card as current_card
    _,ev=campaign
    card=current_card(ev);card['evidence_refs']=[reference]
    raw=json.dumps({'abstain':False,'confidence':.7,'rationale':'Check supplied evidence.','cards':[card]})
    client=Mock();client.chat.return_value=LLMResponse(text=raw,usage={})
    monkeypatch.setattr(planner,'create_client',lambda *a,**kw:client)
    result=planner.call_planner(ev,[],[],tick_id_int=1)
    assert result.valid is valid,result.fail_reason
    if valid:
        assert result.cards[0].evidence_refs == [reference]
    else:
        assert not result.cards and 'unresolved_input_evidence_refs' in result.fail_reason


def test_ambiguous_candidate_route_abbreviation_remains_invalid(monkeypatch, campaign):
    ev, h, c = _supervisor_case(campaign)
    c2 = replace(c)  # Duplicate input IDs cannot establish a unique candidate.
    raw = json.dumps({'abstain': False, 'confidence': 0.7, 'rationale': 'r',
        'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0},
        'candidate_decisions': [{**_dec(c.candidate_id, 'exploit', 1),
                               'evidence_refs': ['candidate_a.recorded_setup_history.row.strict_quality_p25']}], 'actions': []})
    client = Mock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    result = supervisor.call_supervisor(ev, [h], [c, c2])
    assert not result.valid
    assert result.fail_reason == 'schema_fail:no_valid_candidate_decisions:no_resolvable_evidence_refs'
    [rejected] = result.usage['decision_citation_rejections']
    assert rejected['candidate_id'] == c.candidate_id
    assert rejected['reasons'] == [{'ref': 'candidate_a.recorded_setup_history.row.strict_quality_p25', 'code': 'unresolved_input_path'}]


@pytest.mark.parametrize('own_join_exists', [True, False])
def test_relative_route_join_is_scoped_to_the_decision_candidate(monkeypatch, own_join_exists, campaign):
    ev, h, c = _supervisor_case(campaign)
    c2 = replace(c, candidate_id='candidate_b', config_delta={} if own_join_exists else {'nsteps':400})
    raw = json.dumps({'abstain': False, 'confidence': 0.7, 'rationale': 'r',
        'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0},
        'candidate_decisions': [{**_dec(c2.candidate_id, 'exploit', 1),
                               'evidence_refs': ['candidate_b.recorded_setup_history.row.strict_quality_p25']}], 'actions': []})
    client = Mock(); client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **kw: client)
    result = supervisor.call_supervisor(ev, [h], [c, c2])
    assert result.valid is own_join_exists, result.fail_reason
    if own_join_exists:
        assert result.candidate_decisions[0].evidence_refs == ['candidates[1].recorded_setup_history.row.strict_quality_p25']


@pytest.mark.parametrize('bridge', ['canonical_af2_binder_aligned'], indirect=True, ids=['structural'])
@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('field,valid', [
    ('elapsed_wall_h', True),
    ('route_ledger', True),
    ('execution_realization', False),  # report-only in the modern-reasoning view
    ('state_label', False),
    ('route_ledger.nonexistent', False),
])
def test_evidence_summary_prefix_through_role_call(monkeypatch, role, field, valid, campaign):
    ev, h, c = _supervisor_case(campaign)
    ref = 'EvidenceSummary.' + field
    payload = {'abstain': False, 'confidence': .7, 'rationale': 'fixture'}
    module = planner if role == 'planner' else supervisor
    if role == 'planner':
        from trex.tests.fixtures.campaign_control import card as current_card
        card = current_card(ev)
        card['requested_observations'][0]['protocol_id'] = campaign[0].observation_profile
        card['evidence_refs'] = [ref]
        payload['cards'] = [card]
    else:
        payload.update(mode_mixture={'exploit': 1., 'rescue': 0., 'explore': 0.},
                       candidate_decisions=[{**_dec(c.candidate_id, 'exploit', 1),
                                             'evidence_refs': [ref]}],actions=[])
    raw = json.dumps(payload)
    client = Mock()
    client.chat.return_value = LLMResponse(text=raw, usage={})
    monkeypatch.setattr(module, 'create_client', lambda *a, **kw: client)
    result = (planner.call_planner(ev, [], [], tick_id_int=1) if role == 'planner'
              else supervisor.call_supervisor(ev, [h], [c]))
    assert (bool(result.cards) if role == 'planner' else result.valid) is valid, result.fail_reason
    assert result.raw_text == raw
    if valid:
        assert client.chat.call_count == 1
        item = result.cards[0] if role == 'planner' else result.candidate_decisions[0]
        assert item.evidence_refs == ['evidence.' + field]
        if role == 'planner':
            assert result.usage['evidence_reference_repairs']
        else:
            # Current per-decision validation normalizes the exact reference;
            # it does not produce the standalone path's repair metadata key.
            assert not result.usage.get('decision_citation_rejections')
    else:
        if role == 'supervisor':
            assert result.fail_reason == 'schema_fail:no_valid_candidate_decisions:no_resolvable_evidence_refs'
            [rejected] = result.usage['decision_citation_rejections']
            assert rejected['reasons'] == [{'ref': ref, 'code': 'unresolved_input_path'}]
        else:
            # The only card is rejected, so the whole reply is rejected; the reason reaches the re-ask.
            assert not result.valid and result.cards == []
            [rejected] = result.usage['card_rejections']
            assert ref in rejected['reason'] and 'unresolved_input_path' in rejected['reason']
            assert rejected['reason'] in result.fail_reason, result.fail_reason
