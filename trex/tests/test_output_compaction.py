"""Canonical public trace: exact display restoration, unchanged action authority."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, supervisor
from trex.context_profiles import SUPERVISOR_EXPLANATION
from trex.identity import digest
from trex.llm.base import LLMResponse
from trex.output_compaction import adapt_supervisor
from trex.tests.fixtures import prompt_growth as growth

from trex.tests.fixtures.output_compaction import candidate, compact_output  # noqa: F401


def test_current_output_is_copied_without_invented_display_fields():
    raw = compact_output()
    raw['actions'] = [{'action': 'continue', 'resource_increment': {'gpu_h': 0.1}, 'reason': 'explicit model choice'}]
    saved = copy.deepcopy(raw)
    obj, receipt = adapt_supervisor(raw, {'c1': candidate()})
    assert obj == saved == raw and obj is not raw
    assert not {'what', 'why', 'expected_signal', 'stop_or_downgrade_if', 'resource_class', 'rank_in_mode'} & obj['candidate_decisions'][0].keys()
    assert receipt['raw_parsed_sha256'] == receipt['adapted_sha256'] == digest(raw)
    assert receipt['derived_fields'] == []




@pytest.mark.parametrize('mutation', ['unknown_candidate', 'missing_trace', 'missing_action'])
def test_adapter_never_invents_missing_intent_or_authority(mutation):
    raw = compact_output()
    if mutation == 'unknown_candidate':
        raw['candidate_decisions'][0]['candidate_id'] = 'invented'
    elif mutation == 'missing_trace':
        raw['candidate_decisions'][0].pop('reasoning_trace')
    else:
        raw.pop('actions')
    (obj, _) = adapt_supervisor(raw, {'c1': candidate()})
    for field in ('actions',):
        assert (field in obj) == (field in raw)
    for field in ('reasoning_trace',):
        assert (field in obj['candidate_decisions'][0]) == (field in raw['candidate_decisions'][0])
    if mutation in {'unknown_candidate', 'missing_trace'}:
        assert 'what' not in obj['candidate_decisions'][0]

def test_trace_cannot_be_reconstructed_from_why_in_new_profile(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    raw = compact_output()
    raw['candidate_decisions'][0].update(what='candidate', why='interpretation')
    raw['candidate_decisions'][0].pop('reasoning_trace')
    (ok, why) = supervisor._validate_schema(raw, {'c1'}, require_explicit_trace=True)
    assert not ok and 'explicit_reasoning_trace_required' in why

def test_malformed_number_does_not_crash_adapter(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    raw = compact_output()
    raw['candidate_decisions'][0]['global_rank'] = float('nan')
    (obj, receipt) = adapt_supervisor(raw, {'c1': candidate()})
    assert receipt['raw_parsed_sha256'] is None
    assert supervisor._validate_schema(obj, {'c1'}, require_explicit_trace=True) == (False, 'dec[0]:bad_global_rank')

@pytest.mark.parametrize('repair', [False, True])
def test_real_call_path_preserves_raw_text_and_records_derived_provenance(monkeypatch, repair):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    context = growth.build_context(n_rows=100, n_decisions=8, n_failing=0, n_open=1, n_cards=2, n_groups=0, n_plans=0, n_admitted=0)
    context['output_profile'] = SUPERVISOR_EXPLANATION
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = growth.evidence(context)
    (hypotheses, candidates) = growth.supervisor_inputs(context, families_per_card=1)
    raw = json.dumps(compact_output(candidates[0].candidate_id))
    client = MagicMock()
    responses = [LLMResponse(text=raw, usage={})]
    if repair:
        bad = json.loads(raw)
        bad['actions'] = [{'action': 'continue'}]
        responses.insert(0, LLMResponse(text=json.dumps(bad), usage={}))
    client.chat.side_effect = responses
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(supervisor, 'create_client', factory)
    out = supervisor.call_supervisor(evidence, hypotheses, candidates, cfg=supervisor.SupervisorCallConfig())
    assert out.valid, out.fail_reason
    assert out.raw_text == (json.dumps(bad) if repair else raw)
    assert 'what' not in json.loads(out.raw_text)['candidate_decisions'][0]
    from trex.tests.fixtures.decision_views import decision_reason
    assert not hasattr(out.candidate_decisions[0], 'why')
    assert decision_reason(out.candidate_decisions[0]) == json.loads(raw)['candidate_decisions'][0]['reasoning_trace']
    assert out.usage['output_adapter_attempts'][0]['derived_fields'] == []
    assert len(out.usage['output_adapter_attempts']) == 1
    assert client.chat.call_count == 1
    assert out.actions == (bad['actions'] if repair else [])
    assert factory.call_args.kwargs['effort'] == 'medium'
    assert 'resource_class, what, why,' not in client.chat.call_args.kwargs['system']
    assert 'supervisor_explanation' in client.chat.call_args.kwargs['system']
