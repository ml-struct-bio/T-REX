"""Fixtures and helpers that ``test_campaign_control.py`` shares with other test modules."""

from trex.decision_rule_profiles import a5x_decision_rules
import hashlib
import json
import time
from dataclasses import replace
import pytest
from trex import campaign_contract
from trex.campaign_profiles import STRUCTURAL_BINDER_PROFILE, STRUCTURAL_GOAL_PROFILE
from trex.planner import _materialize_cards, _validate_schema
from trex.schemas import LaunchDecision
from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.tranche_controller import bridge, add_final
from trex.tests.fixtures.planner_parsing import _empty_evidence


@pytest.fixture
def campaign(bridge, monkeypatch, tmp_path):
    (adapter, candidate, pdb) = bridge
    structural = adapter.observation_profile == STRUCTURAL_BINDER_PROFILE
    if structural:
        from Bio.SeqUtils import seq1
        from trex.output_identity import chain_sequences
        sequence = seq1(''.join(next(iter(chain_sequences(adapter.target_pdb).values()))))
        context = {'schema': 'trex.target-context',
            'target': {'sequence': sequence, 'sequence_sha256': hashlib.sha256(sequence.encode()).hexdigest(),
                       'residue_start': min(item['canonical'] for item in adapter.target_profile['residue_mapping'])},
            'sources': {}, 'claims': [],
            'objectives': {'allocation': {'profile': 'su_per_worker_gpu_hour'}, 'secondary_goals': []}}
        context_path = tmp_path / 'structural_target_context.json'
        context_path.write_text(json.dumps(context))
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', STRUCTURAL_GOAL_PROFILE)
        monkeypatch.setenv('TREX_TARGET_CONTEXT', str(context_path))
        monkeypatch.setenv('TREX_TARGET_CONTEXT_SHA256', hashlib.sha256(context_path.read_bytes()).hexdigest())
        monkeypatch.setenv('TREX_TARGET_CONTEXT_TARGET_ID', adapter.target.target_id)
    else:
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    adapter.ledger.charge_generation('g', cumulative_gpu_h=0, final=True, full_launch_evaluation=a5x_decision_rules())
    add_final(bridge)
    cap = {'executable': True, 'requires_parent_pdb': True, 'operator_id': 'proteinmpnn_redesign_default', 'lane_id': 'redesign', 'resource_class': 'low', 'runtime_bucket_id': 'fixture', 'native_parameters': {'num_sequences': {'type': 'integer', 'minimum': 1, 'maximum': 100}}, 'output_bound_semantics': {'kind': 'qualified_exact_parameter_bound', 'parameter': 'num_sequences', 'default': 2}}
    monkeypatch.setattr(runtime, 'capabilities', lambda adapter: {'proteinmpnn_redesign': cap})
    adapter.config['campaign'] = {'observation_protocols': {(adapter.observation_profile if structural else 'canonical_af2_target_aligned'): {'kind': 'af2_refold', 'qualified': True, 'executable': True, 'status': 'qualified'}}}
    evidence = replace(_empty_evidence(), target_id=adapter.target.target_id, tick_id='campaign_tick')
    context = runtime.project(adapter, evidence, slots=2)
    evidence = replace(evidence, task_context=context)
    return (adapter, evidence)


def card(evidence):
    parent = evidence.task_context['input_rows'][0]['ref']
    return {'description': 'Observe whether parent sequence alternatives retain the pose. The parent pose exists but retention after redesign is unknown. Measure canonical AF2 retention and reconsider with measured metrics and incomplete evaluations.', 'intent': 'evidence_acquisition', 'evidence_refs': ['evidence'], 'proposals': [{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 2}, 'execution_parent_ref': parent}], 'comparison_refs': [{'ref': parent, 'primary': True}], 'requested_observations': [{'request_id': 'q1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}]}


def built(evidence):
    obj = {'abstain': False, 'confidence': 0.4, 'cards': [card(evidence)], 'rationale': 'observe uncertainty'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    candidate = campaign_contract.build_candidates([hypothesis], evidence)[0]
    return (hypothesis, candidate)


def action(evidence, candidate, *, verb='continue', kind='candidate', local=None, budget=0.1):
    context = evidence.task_context
    result = {'request_id': f'{verb}:{local or candidate.candidate_id}', 'action': verb, 'snapshot_id': context['snapshot_id'], 'subject_ref': {'archive_id': context['archive_id'], 'kind': kind, 'local_id': local or candidate.candidate_id}, 'reason_refs': [context['summary_ref']], 'reason': 'Observed uncertainty justifies this action; obtain the next qualified observation.'}
    if verb in {'continue', 'extend'}:
        result['resource_increment'] = {'gpu_h': budget, 'lease_expires_at': time.time() + 600, 'next_review_after_s': 60}
    return result


def launch(candidate):
    return LaunchDecision('l:' + candidate.candidate_id, 't', candidate.candidate_id, 'selected', None, 'fixture')
