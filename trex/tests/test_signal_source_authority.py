"""Supplemental exact source text must not become new decision authority."""
from dataclasses import replace
import json
from unittest.mock import MagicMock
from trex import supervisor
from trex.candidate_hypotheses import hypothesis_ref
from trex.schemas import ActionCandidate, PlannerOutput, SupervisorOutput, to_jsonable
from trex.selector import SelectorConfig
from trex.tick import supervision
from trex.tick.supervision import SupervisionPhaseDependencies, SupervisionPhaseRequest
from trex.tests.fixtures.campaign_evidence import case_stalled
from trex.tests.fixtures.supervisor_duplicate_priority import _dec, _fake_response, _hyp_and_cand
from trex.tests.fixtures.current_role_record_delivery import ready_current_campaign  # noqa: F401
ARCHIVE_ID = '11111111-1111-4111-8111-111111111111'

def candidate_for(card, candidate_id, *, archive_id=ARCHIVE_ID):
    return ActionCandidate(candidate_id=candidate_id, hypothesis_refs=[hypothesis_ref(card, archive_id=archive_id)], parent_result_id=None, method_family='complexa_beam', config_delta={})

def planner_for(cards):
    return PlannerOutput(True, False,  None, list(cards), 'Use current authority', '{}', {})

def request_for(evidence, cards, candidates):
    return SupervisionPhaseRequest(evidence=evidence, hypotheses=tuple(cards), candidates=tuple(candidates), planner_fallback_reason=None, supervisor_config=supervisor.SupervisorCallConfig(model='authority-fixture',  max_retries=0), tick_id='source-authority', reuse_prior_plan=False, reuse_mode_mixture=None)

from trex.tests.fixtures.signal_source_authority import source_revisions, allocation  # noqa: F401


def current_source_evidence(ready, cards, candidate):
    from trex.execution import campaign_runtime as runtime
    adapter, evidence, _, _ = ready
    # Keep the initial task snapshot fixed while exact source rows are supplemented.
    evidence = runtime.project_evidence(adapter, evidence, actions=[],
        classified_results=[], spawning_actions={}, slots=1)
    for card in cards:
        adapter.archive.append(card)
    adapter.archive.append(candidate)
    return evidence

def test_supervisor_source_wire_and_audit_do_not_grant_supplemental_support(monkeypatch, ready_current_campaign):
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    adapter = ready_current_campaign[0]
    (supported, _) = source_revisions()
    (authority, _) = _hyp_and_cand('unrelated-current-authority')
    candidate = candidate_for(supported, 'needs-supplement', archive_id=adapter.origin)
    evidence = current_source_evidence(ready_current_campaign, [supported, authority], candidate)
    source_before = [to_jsonable(card) for card in (supported, authority)]
    payload = {'abstain': False, 'confidence': 0.8, 'rationale': 'Compare existing evidence', 'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, 'candidate_decisions': [_dec(candidate.candidate_id, 'exploit')], 'actions': []}
    wire = []

    def chat(messages, **kwargs):
        wire.append(json.loads(messages[0]['content'].splitlines()[-1]))
        return _fake_response(json.dumps(payload))
    client = MagicMock()
    client.chat.side_effect = chat
    monkeypatch.setattr(supervisor, 'create_client', lambda *args, **kwargs: client)
    record = MagicMock(return_value='source-audit')
    audit = MagicMock(return_value={})
    request = request_for(evidence, [authority], [candidate])
    baseline = supervisor.call_supervisor(evidence, [authority], [candidate], cfg=request.supervisor_config)
    result = supervision.run_supervision_phase(request, SupervisionPhaseDependencies(supervisor.call_supervisor, record, audit), source_hypotheses=[supported, authority])
    assert baseline.valid and result.supervisor_output.valid
    assert allocation(result.supervisor_output) == allocation(baseline)
    assert result.supervisor_output.actions == baseline.actions == []
    assert result.supervisor_output.candidate_decisions == baseline.candidate_decisions
    assert len(wire) == 2
    assert supported.description not in json.dumps(wire[0])
    assert any((row['hypothesis_id'] == supported.hypothesis_id and row['description'] == supported.description for row in wire[1]['hypotheses']))
    assert 'expected_signal' not in wire[1]['candidates'][0]
    assert supported.description in record.call_args.kwargs['prompt_text']
    assert list(request.hypotheses) == [authority]
    assert [to_jsonable(card) for card in (supported, authority)] == source_before
    assert candidate.hypothesis_refs == [hypothesis_ref(supported, archive_id=adapter.origin)]

def test_source_supplement_does_not_enable_original_no_hypothesis_gate(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, evidence) = case_stalled()
    evidence = replace(evidence, task_context={})
    (supported, _) = source_revisions()
    candidate = candidate_for(supported, 'no-authority')
    call = MagicMock()
    record = MagicMock(return_value='closed-gate-audit')
    monkeypatch.setattr(supervision, 'build_user_prompt', lambda *args, **kwargs: 'source data only')
    result = supervision.run_supervision_phase(request_for(evidence, [], [candidate]), SupervisionPhaseDependencies(call, record, MagicMock(return_value={})), source_hypotheses=[supported])
    call.assert_not_called()
    assert not result.supervisor_output.valid
    assert result.supervisor_output.fail_reason == 'no_hypotheses_or_candidates'
    assert record.call_args.kwargs['usage']['invoked'] is False

def test_default_phase_call_keeps_existing_dependency_signature(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    (_, evidence) = case_stalled()
    evidence = replace(evidence, task_context={})
    (_, authority) = source_revisions()
    candidate = candidate_for(authority, 'original-call-signature')
    calls = []

    def call(evidence_arg, hypotheses_arg, candidates_arg, *, cfg):
        calls.append((hypotheses_arg, candidates_arg))
        return SupervisorOutput(True, False,  None, {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, [], 'Unchanged call contract', '{}', {})
    monkeypatch.setattr(supervision, 'build_user_prompt', lambda *args, **kwargs: 'ordinary payload')
    result = supervision.run_supervision_phase(request_for(evidence, [authority], [candidate]), SupervisionPhaseDependencies(call, MagicMock(return_value='audit'), MagicMock(return_value={})))
    assert result.supervisor_output.valid
    assert calls == [([authority], [candidate])]

def test_presented_exact_source_evidence_remains_a_valid_citation(monkeypatch, ready_current_campaign):
    from trex import evidence_refs
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    adapter = ready_current_campaign[0]
    (source, _) = source_revisions()
    hidden = 'exact_source_measurement_now_shown_with_its_hypothesis'
    source = replace(source, evidence_refs=[hidden])
    (authority, _) = _hyp_and_cand('original-citation-authority')
    candidate = candidate_for(source, 'source-citation-boundary', archive_id=adapter.origin)
    evidence = current_source_evidence(ready_current_campaign, [source, authority], candidate)
    shown_id = source.hypothesis_id
    decision = {**_dec(candidate.candidate_id, 'exploit'), 'evidence_refs': [shown_id, hidden]}
    payload = {'abstain': False, 'confidence': 0.8, 'rationale': 'Cite supplied source data', 'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, 'candidate_decisions': [decision], 'actions': []}
    clean = {**payload, 'candidate_decisions': [{**decision, 'evidence_refs': [shown_id]}]}
    (wires, allowed_sets) = ([], [])
    original_normalize = evidence_refs.normalize_input_references

    def observed_normalize(response, prompt, allowed, *, source_expansions=()):
        allowed_sets.append(set(allowed))
        return original_normalize(response, prompt, allowed, source_expansions=source_expansions)
    monkeypatch.setattr(evidence_refs, 'normalize_input_references', observed_normalize)

    def chat(messages, **kwargs):
        wires.append(json.loads(messages[0]['content'].splitlines()[-1]))
        return _fake_response(json.dumps(payload if len(wires) == 1 else clean))
    client = MagicMock()
    client.chat.side_effect = chat
    monkeypatch.setattr(supervisor, 'create_client', lambda *args, **kwargs: client)
    result = supervisor.call_supervisor(evidence, [authority], [candidate], cfg=supervisor.SupervisorCallConfig(model='authority-fixture',  max_retries=0), source_hypotheses=[source, authority])
    assert source.description in json.dumps(wires[0]) and shown_id in json.dumps(wires[0])
    assert hidden in json.dumps(wires[0])
    assert allowed_sets and all((hidden in allowed for allowed in allowed_sets))
    assert all((shown_id in allowed for allowed in allowed_sets))
    assert result.valid, result.fail_reason
    assert len(result.candidate_decisions) == 1
    assert result.candidate_decisions[0].evidence_refs == [shown_id, hidden]
    assert not hasattr(candidate, 'evidence_refs')
    assert source.evidence_refs == [hidden]
