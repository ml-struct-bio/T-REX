"""Evidence follows exact sources without extending action or citation authority.

CPU boundary cases; providers, native predictors and biological effects are not
qualified by these synthetic inputs.
"""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, evidence_refs, supervisor
from trex.candidate_hypotheses import candidate_evidence_refs, hypothesis_ref, hypothesis_revision_index, load_observation_input_refs, observation_input_refs
from trex.execution.tranches import TrancheLedger
from trex.identity import RecordRef, digest
from trex.llm.context_packing import _candidates, _core_candidates, _core_hypotheses, _hypotheses, pack_request
from trex.observations import dispatch, ledger as observation_ledger
from trex.schemas import ActionCandidate, PlannerOutput, to_jsonable
from trex.tests.fixtures.campaign_evidence import case_stalled
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.signal_source_authority import allocation, source_revisions
from trex.tests.fixtures.supervisor_duplicate_priority import _dec, _fake_response, _hyp_and_cand
ARCHIVE_ID = '11111111-1111-4111-8111-111111111111'
FOREIGN_ARCHIVE_ID = '22222222-2222-4222-8222-222222222222'

def candidate_for(card, candidate_id, *, archive_id=ARCHIVE_ID):
    return ActionCandidate(candidate_id=candidate_id, hypothesis_refs=[hypothesis_ref(card, archive_id=archive_id)], parent_result_id=None, method_family='complexa_beam', config_delta={})

def payload_for(evidence, cards, candidate, form):
    payload = json.loads(supervisor.build_user_prompt(evidence, cards, [candidate]))
    if form == 'packed':
        return json.loads(pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    if form in {'compact', 'core'}:
        _candidates(payload)
        _hypotheses(payload)
    if form == 'core':
        _core_candidates(payload)
        _core_hypotheses(payload)
    return payload

@pytest.mark.parametrize('form', ['full', 'compact', 'core', 'packed'])
def test_exact_source_list_is_visible_without_candidate_copy(campaign, form):
    (adapter, evidence, original, _) = compiled(campaign)
    original = replace(original, evidence_refs=['older_measured_result', 'failed_complexa_attempt'])
    newer = replace(original, description='Different later strategy', evidence_refs=['newer_measurement'])
    candidate = campaign_contract.build_candidates([original], evidence)[0]
    payload = payload_for(evidence, [original, newer], candidate, form)
    row = payload['candidates'][0]
    source = next((h for h in payload['hypotheses'] if h.get('ref') == row['hypothesis_refs'][0]))
    assert source['evidence_refs'] == original.evidence_refs
    assert source['evidence_refs'] != newer.evidence_refs
    assert 'evidence_refs' not in row and 'evidence_ref_count' not in row
    assert not hasattr(candidate, 'evidence_refs')
    assert candidate_evidence_refs(candidate, hypothesis_revision_index([original, newer]), archive_id=adapter.origin) == original.evidence_refs
    assert original.evidence_refs == ['older_measured_result', 'failed_complexa_attempt']

@pytest.mark.parametrize('damage', ['newer_only', 'wrong_hash', 'foreign_origin'])
def test_missing_or_foreign_source_never_supplies_its_evidence(damage):
    (original, latest) = source_revisions()
    original = replace(original, evidence_refs=['exact_old_measurement'])
    latest = replace(latest, evidence_refs=['same_id_new_measurement'])
    candidate = candidate_for(original, 'source-boundary')
    supplied = [latest] if damage == 'newer_only' else [original, latest]
    if damage != 'newer_only':
        ref = candidate.hypothesis_refs[0]
        candidate = replace(candidate, hypothesis_refs=[replace(ref, row_sha256='f' * 64 if damage == 'wrong_hash' else ref.row_sha256, archive_id=FOREIGN_ARCHIVE_ID if damage == 'foreign_origin' else ref.archive_id)])
    assert candidate_evidence_refs(candidate, hypothesis_revision_index(supplied), archive_id=ARCHIVE_ID) == []
    assert not hasattr(candidate, 'evidence_refs')

def current_evidence(campaign, monkeypatch):
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    return campaign[1]


def wire_client(monkeypatch, responses, wire):
    client = MagicMock()

    def chat(messages, **kwargs):
        wire.append(json.loads(messages[0]['content'].splitlines()[-1]))
        return _fake_response(json.dumps(responses[min(len(wire) - 1, len(responses) - 1)]))
    client.chat.side_effect = chat
    monkeypatch.setattr(supervisor, 'create_client', lambda *args, **kwargs: client)
    return client

def output_for(candidate, citations):
    return {'actions': [], 'abstain': False, 'confidence': 0.8, 'rationale': 'Cite actual provided evidence', 'mode_mixture': {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, 'candidate_decisions': [{**_dec(candidate.candidate_id, 'exploit'), 'evidence_refs': list(citations)}]}

def test_shown_exact_source_citation_is_accepted_without_supplemental_support(monkeypatch, campaign):
    evidence = current_evidence(campaign, monkeypatch)
    (source, _) = source_revisions()
    source = replace(source, evidence_refs=['actually_shown_earlier_measurement'])
    (authority, _) = _hyp_and_cand('unrelated-current-authority')
    authority_before = to_jsonable(authority)
    source_before = to_jsonable(source)
    candidate = candidate_for(source, 'bound-source-citation', archive_id=evidence.task_context['archive_id'])
    response = output_for(candidate, source.evidence_refs)
    wire = []
    wire_client(monkeypatch, [response], wire)
    result = supervisor.call_supervisor(evidence, [authority], [candidate], cfg=supervisor.SupervisorCallConfig(model='evidence-authority',  max_retries=0), source_hypotheses=[source, authority])
    assert result.valid, result.fail_reason
    shown = next((h for h in wire[0]['hypotheses'] if h['hypothesis_id'] == source.hypothesis_id))
    assert shown['evidence_refs'] == source.evidence_refs
    assert 'evidence_refs' not in wire[0]['candidates'][0]
    assert result.candidate_decisions[0].evidence_refs == source.evidence_refs
    assert to_jsonable(authority) == authority_before and to_jsonable(source) == source_before

def test_unshown_unknown_citation_is_rejected_and_never_added_to_allowlist(monkeypatch, campaign):
    evidence = current_evidence(campaign, monkeypatch)
    (source, _) = source_revisions()
    source = replace(source, evidence_refs=['shown_source_measurement'])
    (authority, _) = _hyp_and_cand('current-citation-authority')
    candidate = candidate_for(source, 'unknown-citation', archive_id=evidence.task_context['archive_id'])
    unknown = 'unshown_private_measurement'
    bad = output_for(candidate, [source.hypothesis_id, unknown])
    clean = output_for(candidate, [source.hypothesis_id])
    (wire, allowed_sets) = ([], [])
    wire_client(monkeypatch, [bad, clean], wire)
    normalize = evidence_refs.normalize_input_references

    def observed(response, prompt, allowed, *, source_expansions=()):
        allowed_sets.append(set(allowed))
        return normalize(response, prompt, allowed, source_expansions=source_expansions)
    monkeypatch.setattr(evidence_refs, 'normalize_input_references', observed)
    result = supervisor.call_supervisor(evidence, [authority], [candidate], cfg=supervisor.SupervisorCallConfig(model='evidence-authority',  max_retries=0), source_hypotheses=[source, authority])
    assert result.valid, result.fail_reason
    assert allowed_sets and all((unknown not in allowed for allowed in allowed_sets))
    assert all((unknown not in json.dumps(payload) for payload in wire))
    assert result.candidate_decisions[0].evidence_refs == [source.hypothesis_id]
    assert source.evidence_refs == ['shown_source_measurement']

def test_candidate_decision_still_requires_nonempty_valid_citations(monkeypatch, campaign):
    evidence = current_evidence(campaign, monkeypatch)
    (source, _) = source_revisions()
    candidate = candidate_for(source, 'decision-citation-contract', archive_id=evidence.task_context['archive_id'])
    allowed = supervisor._allowed_evidence_refs(evidence, [source], [candidate])
    for (refs, failure) in (([], 'evidence_refs_empty'), (['not_a_shown_reference'], 'unknown_evidence_refs')):
        response = output_for(candidate, refs)
        (ok, reason) = supervisor._validate_schema(response, {candidate.candidate_id}, allowed_evidence_refs=allowed, candidate_by_id={candidate.candidate_id: candidate}, hypothesis_by_id={source.hypothesis_id: source})
        assert not ok and failure in reason

def observation_fixture(*, archive_id=ARCHIVE_ID):
    """Use the real ledger admission and dispatch builders with synthetic pose IDs."""
    admitted = RecordRef(archive_id, 'result', 'admitted-input', 'a' * 64)
    parent = RecordRef(archive_id, 'result', 'execution-parent', 'b' * 64)
    state = {'archive_id': archive_id, 'batches': {}, 'obligations': {}}
    identity = {'schema': 'fixture_observation_identity', 'input_pose': 'same_exact_pose'}
    (oid, created) = observation_ledger.add(state, request_key=digest(identity), kind='complex_prediction', protocol_id='fixture_R_v1', protocol_spec_sha256='c' * 64, molecule_key='fixture-molecule', batch_id='fixture-batch', input_ref=admitted.to_dict(), frozen={'source_ref': parent.to_dict(), 'path': '/fixture/input.pdb', 'file_sha256': 'd' * 64, 'target_chains': ['A'], 'binder_chain': 'B'}, request_identity=identity, execution_family='observation_esmfold2_r', attempt_cap_gpu_h=0.1, max_attempts=1, barrier_contract='advisory_non_blocking', alias='fixture-request', request={'request_id': 'fixture-request'})
    assert created
    candidate = dispatch.candidates(state)[0]
    assert candidate.parent_result_id == parent.local_id
    assert admitted.local_id != parent.local_id
    return (state, candidate, oid, admitted, parent)

def test_advisory_evidence_uses_admitted_input_not_frozen_execution_parent():
    (state, candidate, oid, admitted, parent) = observation_fixture()
    inputs = observation_input_refs([candidate], state)
    assert inputs == {oid: admitted}
    assert candidate_evidence_refs(candidate, observation_inputs=inputs) == [admitted.key]
    assert parent.key not in candidate_evidence_refs(candidate, observation_inputs=inputs)
    assert not hasattr(candidate, 'evidence_refs')

@pytest.mark.parametrize('damage', ['absent', 'protocol', 'family', 'frozen_payload', 'foreign_input'])
def test_advisory_evidence_never_guesses_missing_or_mismatched_input(damage):
    (state, candidate, oid, admitted, parent) = observation_fixture()
    state = deepcopy(state)
    record = observation_ledger.records(state)[oid]
    if damage == 'absent':
        observation_ledger.records(state).clear()
    elif damage == 'protocol':
        record['protocol_id'] = 'different_protocol'
    elif damage == 'family':
        record['execution_family'] = 'different_family'
    elif damage == 'frozen_payload':
        record['frozen_input']['file_sha256'] = 'e' * 64
    else:
        record['input_ref'] = replace(admitted, archive_id=FOREIGN_ARCHIVE_ID).to_dict()
    inputs = observation_input_refs([candidate], state)
    assert inputs == {oid: None}
    assert candidate_evidence_refs(candidate, observation_inputs=inputs) == []
    assert candidate_evidence_refs(candidate) == []

def test_observation_inputs_are_loaded_once_for_multiple_candidates(tmp_path, monkeypatch):
    (state, candidate, oid, admitted, _) = observation_fixture()
    (tmp_path / 'sequence_tranches.json').write_text('{}')
    reads = []

    def read(ledger):
        reads.append(ledger.root)
        return state
    monkeypatch.setattr(TrancheLedger, '_read_view', read)
    another = replace(candidate, candidate_id='second-presentation-of-same-observation')
    result = load_observation_input_refs(SimpleNamespace(root=tmp_path), [candidate, another])
    assert result == {oid: admitted}
    assert reads == [tmp_path]

def test_missing_observation_ledger_stays_explicit_without_creating_files(tmp_path):
    (_, candidate, oid, _, _) = observation_fixture()
    before = sorted(tmp_path.iterdir())
    assert load_observation_input_refs(SimpleNamespace(root=tmp_path), [candidate]) == {oid: None}
    assert sorted(tmp_path.iterdir()) == before

def test_admitted_input_remains_resolvable_for_recorded_prior_attempt():
    (state, candidate, oid, admitted, _) = observation_fixture()
    observation_ledger.records(state)[oid].update(status='queued', attempts=[{'token': 'past-attempt', 'status': 'failed'}])
    inputs = observation_input_refs([candidate], state)
    assert inputs == {oid: admitted}
    assert candidate_evidence_refs(candidate, observation_inputs=inputs) == [admitted.key]

@pytest.mark.parametrize('form', ['full', 'core', 'packed'])
def test_advisory_input_and_source_evidence_both_reach_the_public_view(monkeypatch, campaign, form):
    from trex.llm import context_blocks, retention_policy
    evidence = current_evidence(campaign, monkeypatch)
    (state, candidate, oid, admitted, _) = observation_fixture(archive_id=evidence.task_context['archive_id'])
    (source, _) = source_revisions()
    source = replace(source, evidence_refs=['source_hypothesis_measurement'])
    candidate = replace(candidate, hypothesis_refs=[hypothesis_ref(source, archive_id=evidence.task_context['archive_id'])])
    inputs = observation_input_refs([candidate], state)
    payload = json.loads(supervisor.build_user_prompt(evidence, [source], [candidate], observation_inputs=inputs).splitlines()[-1])
    assert 'observation_inputs' not in retention_policy.unclassified(payload)
    assert context_blocks.block_of('observation_inputs') == 'A'
    if form == 'core':
        _candidates(payload)
        _hypotheses(payload)
        _core_candidates(payload)
        _core_hypotheses(payload)
    elif form == 'packed':
        result = pack_request(payload, supervisor.supervisor_system_prompt(), role='supervisor')
        payload = json.loads(result['validation_payload'])
    assert payload['observation_inputs'][oid] == {'ref': admitted.to_dict()}
    assert payload['hypotheses'][0]['evidence_refs'] == source.evidence_refs
    assert 'evidence_refs' not in payload['candidates'][0]
    allowed = supervisor._allowed_evidence_refs(evidence, [source], [candidate], observation_inputs=inputs)
    assert admitted.key in allowed and source.evidence_refs[0] in allowed
