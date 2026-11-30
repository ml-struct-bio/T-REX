"""Rank gaps, role restarts, the core card form, unsent inputs, verdicts and typed refs.

A deferral closes its own rank gap; a Supervisor whose response could not be accepted does
not restart a valid Planner; the core card form keeps this tick's question and conditions;
an admission refusal is an unsent input and lookup refs use the one typed-ref rule; a record
from another node has one verdict; assessment evidence refs use the typed-ref rule too.
"""
import copy
import json
import os
import time
import pytest
from unittest.mock import MagicMock
from trex import controller, decision_dependencies, planner
from trex.execution import cutoff
from trex.execution.provider_budget import ProviderAdmissionDenied
from trex.llm import lookup_dialogue as dialogue
from trex.llm import context_packing as cp
from trex.llm import call_outcome
from trex.llm.call_outcome import call_failure_reason, classify_call
from trex.proton import preparation
from trex.tests.fixtures.lookup_dialogue import reply, request
from trex.tests.fixtures.campaign_control import bridge, campaign
from trex.tests.test_simple_controller_preparation_liveness import _charge, _entry, _launched_then_restarted, _stop
from trex.tests.fixtures.simple_controller_role_time import _supervise
from trex.tests.fixtures.tranche_loop_async import VALID

def _decisions(*ranks):
    return [{'candidate_id': f'c{r}', 'mode': 'exploit', 'global_rank': r} for r in ranks]

def test_a_deferral_closes_the_rank_gap_it_made():
    obj = {'candidate_decisions': _decisions(1, 2, 3)}
    out = decision_dependencies.defer(obj, {'proposals': [{'proposal': 'candidate_decisions:0', 'eligible': False}]})
    assert [d['candidate_id'] for d in out['candidate_decisions']] == ['c2', 'c3']
    assert [d['global_rank'] for d in out['candidate_decisions']] == [1, 2], "the model's order, renumbered"
    assert obj['candidate_decisions'][1]['global_rank'] == 2, 'the raw response is not modified'

@pytest.mark.parametrize('bad_mode', [[], {}, None], ids=['list', 'dict', 'missing'])
def test_a_malformed_mode_does_not_break_the_rank_compaction(bad_mode):
    """An unhashable mode does not raise TypeError before validation."""
    obj = {'candidate_decisions': _decisions(1, 2)}
    obj['candidate_decisions'][0]['mode'] = bad_mode
    out = decision_dependencies.defer(obj, {'proposals': [{'proposal': 'candidate_decisions:0', 'eligible': False}]})
    assert [(d['candidate_id'], d['global_rank']) for d in out['candidate_decisions']] == [('c2', 1)], 'global rank compacted without requiring a hashable mode'

def test_a_model_written_rank_gap_is_not_repaired():
    obj = {'candidate_decisions': _decisions(1, 3)}
    out = decision_dependencies.defer(obj, {'proposals': [{'proposal': 'candidate_decisions:0', 'eligible': False}]})
    assert [d['global_rank'] for d in out['candidate_decisions']] == [3], "the validator still sees the model's gap"
RESPONSE_KINDS = ['cli_turn_contract', 'context_ceiling', 'context_lookup_budget_exhausted', 'empty_response', 'refusal', 'truncation']

def test_the_response_failure_set_is_the_decided_one():
    assert getattr(call_outcome, 'RESPONSE_FAILURES', None) == set(RESPONSE_KINDS)

@pytest.mark.parametrize('kind', RESPONSE_KINDS)
def test_supervisor_response_failures_are_not_communication_failures(kind):
    exc = dialogue.ContextRequestError('x', {}, failure_kind=kind)
    reason = call_failure_reason(exc, role='supervisor')
    assert reason.startswith('schema_fail:')
    assert call_failure_reason(exc).startswith('call_error:'), 'the Planner keeps its label and 60 s retry'
    summary = {**VALID, 'supervisor': {'valid': False}, 'fallback_reason': reason}
    assert not controller._decision_transport_failed(summary)
    assert controller._zero_approval_hold_applies(summary), 'a valid Planner waits for state change or replan'
    before = classify_call(valid=False, abstain=False, fail_reason=call_failure_reason(exc), usage={'failure_kind': kind})
    after = classify_call(valid=False, abstain=False, fail_reason=reason, usage={'failure_kind': kind})
    assert after == before, 'call_outcome keeps the precise class'

@pytest.mark.parametrize('kind', [None, 'authentication', 'timeout', 'stopped'])
def test_supervisor_communication_failures_keep_the_retry(kind):
    exc = dialogue.ContextRequestError('x', {'timeout_scope': 'call_timeout'} if kind == 'timeout' else {}, failure_kind=kind)
    reason = call_failure_reason(exc, role='supervisor')
    assert reason.startswith('call_error:')
    assert controller._decision_transport_failed({**VALID, 'supervisor': {'valid': False}, 'fallback_reason': reason})

def test_a_truncated_supervisor_response_holds_instead_of_rerunning_the_planner(campaign, monkeypatch):

    def provider(clock, evidence):
        truncated = reply({'abstain': True, 'candidate_decisions': [], 'actions': [], 'rationale': 'cut'})
        truncated.usage['failure_kind'] = 'truncation'
        return truncated
    (out, client, _) = _supervise(campaign, monkeypatch, provider)
    assert not out.valid and out.fail_reason.startswith('schema_fail:'), out.fail_reason
    summary = {**VALID, 'supervisor': {'valid': False}, 'fallback_reason': out.fail_reason}
    assert controller._zero_approval_hold_applies(summary)


def _denied(attempts):
    """The Claude CLI's shape: the client's error carries its attempt count, caused by the denial."""
    from trex.llm.claude_cli_client import ClaudeCLIError
    error = ClaudeCLIError('Frozen provider call ceiling reached', usage={} if attempts is None else {'attempt_count': attempts})
    error.__cause__ = ProviderAdmissionDenied('Frozen provider call ceiling reached', reason='attempt_limit')
    return error

@pytest.mark.parametrize('case', ['first_input', 'after_sent_input', 'retry_denied', 'attempts_unknown'])
def test_only_a_refusal_with_zero_attempts_is_an_unsent_input(campaign, monkeypatch, tmp_path, case):
    """A retry refused after an attempt keeps
    that request as the attempted input; so does a refusal that reports no attempt count."""
    from functools import partial
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    monkeypatch.setattr(dialogue, '_recovering', lambda : True)
    monkeypatch.setenv('TREX_LLM_AUDIT_DIR', str(tmp_path / 'inputs'))
    refused = _denied({'first_input': 0, 'after_sent_input': 0, 'retry_denied': 1, 'attempts_unknown': None}[case])
    client = MagicMock()
    client.chat.side_effect = [reply(request(evidence)), refused] if case == 'after_sent_input' else [refused]
    with pytest.raises(dialogue.ContextRequestError, match='ClaudeCLIError') as caught:
        dialogue.chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, [], []), system_prompt=planner.planner_system_prompt(), cfg=planner.PlannerCallConfig(), create_client=lambda *a, **k: client, parse_json=planner._extract_json, resolver=partial(runtime.resolve_context_refs, adapter, evidence.task_context))
    usage = caught.value.usage
    if case == 'after_sent_input':
        sent = usage['context_calls'][-1]
        for key in ('input_artifact', 'unpacked_input_artifact', 'context_packing'):
            assert usage.get(key) == sent.get(key)
        assert usage['input_artifact'] != usage['unsent_input_artifact']
    elif case == 'first_input':
        assert usage['unsent_input_artifact']['sha256']
        assert 'input_artifact' not in usage and 'context_packing' not in usage
    else:
        assert usage['input_artifact']['sha256'] and 'unsent_input_artifact' not in usage

@pytest.mark.parametrize('attempts', [0, 1, None], ids=['refused_before_attempt', 'retry_refused_after_attempt', 'attempts_not_reported'])
def test_a_refused_redecision_keeps_its_attempt_on_record(campaign, monkeypatch, attempts):
    """The earlier supported decision is returned either way; a reported attempted
    re-decision request (and its usage) stays in the call record, and none is invented."""
    from trex.tests.fixtures.dependency_local_failure import two_parents
    from trex.tests.test_dependency_redecision import final
    from trex.tests.fixtures.output_contract_v2 import response
    (_, evidence, blocked, good) = two_parents(campaign, monkeypatch, planner, False)
    obj = final(blocked)
    obj['cards'].append(good)
    client = MagicMock()

    def answer(messages, **kwargs):
        if client.chat.call_count > 1:
            refused = _denied(attempts)
            refused.usage.update({'cost_usd': 0.02} if attempts else {})
            raise refused
        result = response(obj)
        result.usage.update(cost_usd=0.1, input_tokens=10, output_tokens=2, attempt_count=1)
        return result
    client.chat.side_effect = answer
    monkeypatch.setattr(planner, 'create_client', lambda *a, **kw: client)
    out = planner.call_planner(evidence, [], [], tick_id_int=1)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert out.usage['dependency_deferrals']['reason'] == 'redecision_provider_budget_exhausted'
    calls = out.usage['context_calls']
    assert len(calls) == 1 + bool(attempts)
    assert out.usage['cost_usd'] == pytest.approx(0.1 + 0.02 * bool(attempts))
    if attempts:
        assert calls[1]['raw_response'] is None and calls[1]['input_artifact'] != calls[0]['input_artifact']
    assert out.usage['input_artifact'] == calls[0]['input_artifact'], 'the decision stays bound to its own input'

def test_lookup_refs_use_the_one_typed_ref_rule():
    with pytest.raises(ValueError) as caught:
        dialogue._lookup_identity('needs_context_refs', {'local_id': 'x'}, 'refs[0]')
    assert 'refs[0] must have exactly' in str(caught.value) and '__init__' not in str(caught.value)
    with pytest.raises(ValueError, match='refs\\[1\\] must be a typed ref object'):
        dialogue._lookup_identity(dialogue.STRUCTURE_REQUEST, ['x'], 'refs[1]')

def test_a_record_from_another_node_has_one_verdict(tmp_path, monkeypatch):
    (adapter, job_id, proc) = _launched_then_restarted(tmp_path, monkeypatch)
    _stop(proc, job_id)
    started = preparation._jobs_root(adapter) / job_id / 'started.json'
    record = json.loads(started.read_text())
    record['process']['node'] = 'another-node'
    started.write_text(json.dumps(record))
    entry = _entry(adapter, job_id)
    assert preparation._liveness(preparation._recorded_process(entry)) == 'exited'
    shutdown = preparation.shutdown(adapter, deadline=time.time() + 10)
    assert shutdown['errors'] == [] and _charge(adapter, job_id) != 'reserved'
    assert cutoff.close(adapter, deadline=time.time() + 60, reason='another_node')['status'] == 'closed'

def test_an_assessment_evidence_ref_gets_the_typed_ref_message(campaign, monkeypatch):
    from trex.tests.fixtures.assessment_memory import invoke, setup_question, update_for
    (_, evidence, hypothesis) = setup_question(campaign, monkeypatch)
    extra = {**evidence.task_context['input_rows'][0]['ref'], 'note': 'x'}
    (out, _) = invoke(evidence, [update_for(evidence, hypothesis, evidence_refs=[extra]), update_for(evidence, hypothesis)], monkeypatch)
    assert len(out.assessment_updates) == 1, 'the valid update is still accepted'
    reason = out.usage['assessment_rejections'][0]['reason']
    assert 'evidence_refs[0] must have exactly' in reason and "unexpected ['note']" in reason
    assert '__init__' not in reason

def test_emergency_packing_keeps_this_ticks_cards(campaign, monkeypatch):
    """At the smallest ceiling that still packs a
    real Supervisor request, the final wire keeps the card's claim, question and expected
    information; below it the request fails (context_ceiling) instead of dropping them."""
    from trex import campaign_contract, supervisor
    from trex.tests.fixtures.campaign_control import card
    from trex.tests.fixtures.dependency_local_failure import modern_view
    from trex.tests.test_dependency_redecision import final, gated
    (_, evidence) = campaign
    evidence = gated(modern_view(evidence, monkeypatch))
    c = card(evidence)
    c.update(description='REVIEW_CLAIM_' + 'C' * 380)
    hypotheses = planner._materialize_cards(final(c), target_id=evidence.target_id, tick_id=1)
    candidates = campaign_contract.build_candidates(hypotheses, evidence)
    body = json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))
    system = supervisor.supervisor_system_prompt(compact_output=True, output_profile=evidence.task_context['output_profile'], campaign_context=evidence.task_context)
    (low, high, best) = (1000, cp.request_bytes(system, json.dumps(body)) + 10000, None)
    while low <= high:
        middle = (low + high) // 2
        try:
            packed = cp.pack_request(body, system, max_bytes=middle, role='supervisor')
        except ValueError:
            low = middle + 1
            continue
        (best, high) = (packed, middle - 1)
    assert best is not None
    wire = best['system'] + '\n' + best['payload']
    assert c['description'] in wire
