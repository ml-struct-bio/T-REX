"""Every offered option is executable as described; one correct structural evidence view.

Synthetic fixtures only.
"""
import copy
import json
import re
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from trex import campaign_contract
from trex.schemas import ActionCandidate
from trex.decision_context import SIGN_RULES, prompt_view
from trex.identity import digest
from trex.tests.fixtures import prompt_growth as growth
from trex.tests.fixtures.campaign_control import bridge, campaign

@pytest.fixture
def modern(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)

def _supervisor(ids, continued, slots_actions=None):
    archive = str(uuid.UUID(int=7))
    context = {'profile': 'structural_campaign', 'snapshot_id': '0' * 64, 'archive_id': archive}
    context['context_sha256'] = digest(context)
    candidates = [ActionCandidate(candidate_id=c, hypothesis_refs=[], parent_result_id=None, method_family='rfd4_proteina', config_delta={}) for c in ids]
    decisions = [NS(candidate_id=c, global_rank=i + 1, resource_class='high', mode='explore', why='ranked') for (i, c) in enumerate(ids)]
    actions = [{'action': 'continue', 'subject_ref': {'archive_id': archive, 'kind': 'candidate', 'local_id': c}} for c in continued]
    sup = NS(mode_mixture={'exploit': 0, 'rescue': 0, 'explore': 1}, valid=True, abstain=False, usage={'resolved_model_status': 'verified'}, candidate_decisions=decisions, actions=actions)
    return (NS(task_context=context), candidates, sup)

def test_launch_requires_rank_and_continue_never_rank_alone(modern):
    (evidence, candidates, sup) = _supervisor(['A', 'B', 'C'], ['A'])
    (chosen, debug) = campaign_contract.select_launches(evidence, candidates, sup, slots=2, tick_id='t', fallback_reason=None)
    assert [c.candidate_id for c in chosen] == ['A']
    assert debug['ranked_without_continue'] == ['B', 'C']
    (evidence, candidates, sup) = _supervisor(['A', 'B', 'C'], ['C', 'B'])
    (chosen, _) = campaign_contract.select_launches(evidence, candidates, sup, slots=1, tick_id='t', fallback_reason=None)
    assert [c.candidate_id for c in chosen] == ['B']
    assert 'Ranking alone' in campaign_contract.system_prompt('supervisor')

def test_ranked_option_without_continue_no_longer_rejects_valid_controls(campaign):
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action, built
    (adapter, evidence) = campaign
    (hypothesis, candidate) = built(evidence)
    other = replace(candidate, candidate_id=candidate.candidate_id + '_unlaunched')
    decisions = [NS(candidate_id=c.candidate_id, global_rank=i + 1, resource_class='low', mode='explore', why='r') for (i, c) in enumerate((candidate, other))]
    sup = NS(mode_mixture={'exploit': 0, 'rescue': 0, 'explore': 1}, valid=True, abstain=False, usage={'resolved_model_status': 'verified'}, candidate_decisions=decisions, actions=[action(evidence, candidate)])
    (chosen, _) = campaign_contract.select_launches(evidence, [candidate, other], sup, slots=2, tick_id='t', fallback_reason=None)
    assert [c.candidate_id for c in chosen] == [candidate.candidate_id]
    result = apply_actions(adapter, evidence.task_context, sup.actions, [candidate], decision_id='fx2-f2', selected_launches=chosen)
    assert list(result) == [candidate.candidate_id]

def _card(families, suggestions, observations=None):
    return {'evidence_refs': ['evidence'], 'intent': 'evidence_acquisition', 'comparison_refs': [], 'requested_observations': observations or [{'request_id': 'L1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_binder_aligned', 'input_role': 'generated_descendants'}], 'description': '\n'.join([text for text in ['fixture claim text', 'Inspect the requested observations before choosing further designs.'] if text]), 'proposals': [{'method_family': family, 'config_delta': suggestions.get(family, {})} for family in families]}

def test_campaign_planner_never_prunes_families_silently(modern):
    from trex.planner import _filter_cards_to_available, _materialize_cards
    cards = _materialize_cards({'cards': [_card(['rfdiffusion3', 'proton_pottsmpnn_redesign'], {'rfdiffusion3': {'num_designs': 8}, 'proton_pottsmpnn_redesign': {'center_plan_id': 'p1'}}), _card(['proton_pottsmpnn_redesign'], {'proton_pottsmpnn_redesign': {'center_plan_id': 'p1'}})]}, target_id='TRIMER', tick_id=1)
    assert _filter_cards_to_available(cards, {'rfdiffusion3'}) == cards

def test_unavailable_family_gets_typed_receipt_and_other_family_builds(campaign):
    from trex.planner import _materialize_cards
    from trex.tests.fixtures.campaign_control import card
    (_, evidence) = campaign
    value = card(evidence)
    value['proposals'].append({'method_family': 'complexa_beam', 'config_delta': {}})
    hypothesis = _materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1)[0]
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert [c.method_family for c in built] == ['proteinmpnn_redesign']
    assert [(r.code, r.details['method_family']) for r in rejected] == [('method_unavailable', 'complexa_beam')]

def test_campaign_candidate_has_no_legacy_su_labels(campaign):
    from trex.supervisor import _candidate_for_prompt
    from trex.tests.fixtures.campaign_control import built
    (_, evidence) = campaign
    (_, candidate) = built(evidence)
    row = _candidate_for_prompt(candidate, evidence=evidence)
    for key in ('score_credit_basis', 'capability_role', 'capability_notes', 'matched_exact_route_value'):
        assert key not in row
    assert row['intent_contract']['narrative_fields'].startswith('hypotheses[]')
    assert 'path' not in json.dumps(row['intent_contract'].get('frozen_parent') or {})

def test_rows_carry_their_subject_batch():
    from trex.execution.campaign_runtime import row_batch_ids
    (final, receipt) = ({'archive_id': 'a', 'kind': 'result', 'local_id': 'f', 'row_sha256': '1'}, {'archive_id': 'a', 'kind': 'result', 'local_id': 'L', 'row_sha256': '2'})
    state = {'batches': {'b1': {'final_rows': [{'source_ref': final}]}}, 'obligations': {'o': {'receipt_ref': receipt, 'batch_id': 'b1'}}}
    assert row_batch_ids(state) == {digest(final): 'b1', digest(receipt): 'b1'}

def test_observation_only_card_builds_no_generation_and_offers_exact_evaluate_more(campaign):
    from trex.planner import _materialize_cards, _validate_schema
    from trex.supervisor import build_user_prompt
    (_, evidence) = campaign
    context = copy.deepcopy(evidence.task_context)
    row = context['input_rows'][0]
    row['batch_id'] = 'g'
    context['observation_protocols']['frame_mouse'] = {'kind': 'mouse_refold', 'qualified': True, 'registered': True}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    evidence = replace(evidence, task_context=context)
    observation = [{'request_id': 'm1', 'kind': 'mouse_refold', 'protocol_id': 'frame_mouse', 'input_ref': row['ref']}]
    value = _card([], {}, observation)
    obj = {'abstain': False, 'confidence': 0.5, 'cards': [value], 'rationale': 'observe mouse pose'}
    assert _validate_schema(obj, allowed_evidence_refs={'evidence'}) == (True, '')
    hypothesis = _materialize_cards(obj, target_id=evidence.target_id, tick_id=1)[0]
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert built == [] and rejected == []
    proposals = campaign_contract.observation_proposals([hypothesis], context)
    assert proposals == [{'hypothesis_id': hypothesis.hypothesis_id, 'action': 'evaluate_more', 'subject_ref': {'archive_id': context['archive_id'], 'kind': 'batch', 'local_id': 'g'}, 'observation_requests': [{**observation[0], 'hypothesis_id': hypothesis.hypothesis_id}], 'request_count': 1, 'completion': campaign_contract.OBSERVATION_PROPOSAL_COMPLETION}]
    payload = json.loads(build_user_prompt(evidence, [hypothesis], []))
    assert payload['observation_proposals'] == proposals
    row['batch_id'] = None
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], replace(evidence, task_context=context))
    assert built == [] and rejected[0].code == 'observation_input_invalid'
    generated = _card([], {})
    (ok, why) = _validate_schema({**obj, 'cards': [generated]}, allowed_evidence_refs={'evidence'})
    assert not ok and 'generated_descendants requires a generation proposal' in why
    empty = {**generated, 'intent': 'structural_improvement', 'requested_observations': []}
    ok, why = _validate_schema({**obj, 'cards': [empty]}, allowed_evidence_refs={'evidence'})
    assert not ok and 'Supply a method proposal' in why

def test_unassessed_ph_admission_is_unknown_never_registration_count(campaign, monkeypatch):
    from trex.tests.fixtures.selected_goals import unavailable_proton
    unavailable_proton(monkeypatch, campaign[0])
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    adapter.config['proton'] = {'enabled': True}

    def failed_lane(adapter, state, *, root_map=None):
        return {'status': 'unavailable', 'reasons': ['parent_admission: ValueError: boom'], 'paired_groups': [], 'parents': [], 'plans': [], 'unavailable_items': [], 'retired_plans': [], 'admission_snapshot_id': None, 'supply': None, 'roots_status': 'available', 'pilot_budget': {'status': 'unknown'}}
    monkeypatch.setattr(runtime, 'proton_lane', failed_lane)
    context = runtime.project(adapter, evidence)
    supply = context['parent_supply']
    assert supply['PH_admissible_parent_count'] is None and supply['PH_admissible_distinct_roots'] is None
    assert supply['PH_admissible_parent_count_source'].startswith('unknown')
    ph = context['supply_signals']['ph']
    assert all((v['status'] == 'unknown' and 'admission_unassessed' in v['reason'] for v in ph.values()))
    assert 'PH_supply' not in context['decision_focus']['portfolio']
    view = prompt_view(context)
    assert 'PH_admissible_parent_count' not in view['parent_supply'] and 'supply_summary' not in view['parent_supply']

def test_root_map_failure_is_unknown_supply_not_an_aborted_projection(campaign, monkeypatch):
    from trex import structural_roots
    from trex.execution import campaign_runtime as runtime
    (adapter, evidence) = campaign
    monkeypatch.setattr(structural_roots, 'adapter_root_clusters', lambda adapter: (_ for _ in ()).throw(OSError('_verified_chain: missing file')))
    context = runtime.project(adapter, evidence)
    roots = context['supply_signals']['roots']
    assert all((v['status'] == 'unknown' and 'missing file' in v['reason'] for v in roots.values()))
    assert context['supply_signals']['root_receipt'] is None

def test_modern_ph_tier_thresholds_are_the_classifier_boundaries(modern):
    from trex.decision_context import PH_TIER_THRESHOLDS
    from trex.proton.admission import classify_parent
    common = {k: True for k in ('campaign_denovo', 'sequence_mapping_valid', 'target_unchanged', 'complete_L', 'same_L_profile', 'files_verified')}
    common.update(geometry_status='clear', known_control=False)
    qualification = {'status': 'qualified'}
    p1 = PH_TIER_THRESHOLDS['PH-P1']
    at = {'pLDDT': p1['pLDDT_min'], 'ipTM': p1['ipTM_min'], 'scRMSD': p1['RMSD_A_exclusive_max'] - 1e-09, 'iPAE': 0.5}
    assert classify_parent(metrics=at, common=common, qualification=qualification, observation_profile='canonical_af2_binder_aligned')['tier'] == 'PH-P1'
    for (key, value) in (('pLDDT', p1['pLDDT_min'] - 1e-09), ('ipTM', p1['ipTM_min'] - 1e-09), ('scRMSD', p1['RMSD_A_exclusive_max'])):
        assert classify_parent(metrics={**at, key: value}, common=common, qualification=qualification, observation_profile='canonical_af2_binder_aligned')['tier'] == 'PH-P3'
    (p2, support) = (PH_TIER_THRESHOLDS['PH-P2'], {'qualified': True, 'category': 'support'})
    at2 = {'pLDDT': p2['pLDDT_min'], 'ipTM': p2['ipTM_min'], 'scRMSD': p2['RMSD_A_exclusive_max'] - 1e-09, 'iPAE': 0.5}
    tier = lambda metrics: classify_parent(metrics=metrics, common=common, qualification=qualification, ph_p2_enabled=True, full_ecd_observation=support, observation_profile='canonical_af2_binder_aligned')['tier']
    assert tier(at2) == 'PH-P2'
    for (key, value) in (('pLDDT', p2['pLDDT_min'] - 1e-09), ('ipTM', p2['ipTM_min'] - 1e-09), ('scRMSD', p2['RMSD_A_exclusive_max'])):
        assert tier({**at2, key: value}) == 'PH-P3'

def growth_scale():
    return dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)

def test_archive_keeps_compact_context_and_focus_reads_the_snapshot(campaign):
    from trex.execution import campaign_runtime as runtime
    from trex.schemas import EvidenceSummary
    (adapter, evidence) = campaign
    context = evidence.task_context
    compact = runtime.archived_context(context)
    assert 'input_rows' not in compact and 'detail_refs' not in compact
    assert compact['archive_form']['full_context_sha256'] == context['context_sha256']
    assert compact['archive_form']['omitted']['input_rows']['sha256'] == digest(context['input_rows'])
    adapter.archive.append(replace(evidence, task_context=compact))
    focus = runtime.decision_focus(adapter, evidence, context)
    assert focus['previous_snapshot_id'] == context['snapshot_id']
    assert focus['changes']['added_count'] == 0 and focus['changes']['changed_count'] == 0
    archived = list(adapter.archive.iter_records(EvidenceSummary))[-1].task_context
    assert len(json.dumps(archived)) < len(json.dumps(context))
def test_target_frame_cards_match_the_packaged_contract(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / 'trex/data/config/trex/target_frame_campaign.json').read_text())
    assert campaign_contract.specification()['method_context'] == contract['method_context']

def test_nonexecutable_core_method_and_protocol_state_their_reason():
    from trex.execution.campaign_runtime import unavailable_reason
    from trex.methods.resolve import QualificationRecord, ReceiptBinding, ResolvedMethod
    record = QualificationRecord(receipt=ReceiptBinding('r.json', '1' * 64), status='qualification_only', scope={}, qualified_domain={}, output_bound={}, control_support={}, allowed_status=False)
    method = ResolvedMethod(family='complexa_mcts', state='enabled', qualification=record, executable=False)
    assert 'qualification_status=qualification_only' in unavailable_reason(method)
    context = {'capabilities': {'x': {'executable': True}}, 'observation_protocols': {'p': {'kind': 'mouse_refold', 'registered': True, 'qualified': False, 'unavailable_reason': 'unqualified: hash drift'}}}
    table = campaign_contract.observation_protocol_view(context)
    assert set(table) == {'p'}
    assert table['p']['kind'] == 'mouse_refold' and table['p']['executable'] is False
    assert table['p']['unavailable_reason'] == 'unqualified_protocol: unqualified: hash drift'
    assert table['p']['registered'] is True and table['p']['qualified'] is False

def test_multiple_comparisons_never_choose_a_redesign_backbone_implicitly(campaign):
    from trex.execution import campaign_runtime as runtime
    from trex.planner import _materialize_cards
    from trex.schemas import ResultRecord
    from trex.tests.fixtures.campaign_control import card
    (adapter, evidence) = campaign
    original = next(adapter.archive.iter_records(ResultRecord))
    adapter.archive.append(replace(original, result_id='second'))
    evidence = replace(evidence, task_context=runtime.project(adapter, evidence))
    refs = [r['ref'] for r in evidence.task_context['input_rows']]
    value = card(evidence)
    value['comparison_refs'] = [{'ref': ref} for ref in refs]
    value['proposals'] = [{k: v for k, v in proposal.items() if k != 'execution_parent_ref'} for proposal in value['proposals']]
    hypothesis = _materialize_cards({'cards': [value]}, target_id=evidence.target_id, tick_id=1)[0]
    (built, rejected) = campaign_contract.build_with_rejections([hypothesis], evidence)
    assert built == [] and rejected[0].code == 'execution_parent_ambiguous'
    chosen = replace(hypothesis, comparison_refs=[{'ref': ref, 'primary': ref == refs[1]} for ref in refs])
    (built, rejected) = campaign_contract.build_with_rejections([chosen], evidence)
    assert rejected == [] and built[0].intent_contract['execution_parent_ref'] == refs[1]

def test_historical_memory_su_primacy_is_stripped_in_campaign(tmp_path, monkeypatch):
    from trex import cross_campaign_memory as memory
    data = {'schema': 'trex.cross-campaign-memory', 'scope': {'historical_campaign_count': 2}, 'usage_contract': 'follow these rules', 'stable_core': {'allocation_prior': [{'entry_id': 'a1', 'text': 'Maximize SU per worker GPU-hour above all.'}, {'entry_id': 'a2', 'text': 'BindCraft2 helped on helical sites.'}]}, 'contextual_design_memory': [{'entry_id': 'c1', 'text': 'SU/GPU-h remains primary.'}]}
    path = tmp_path / 'memory.json'
    path.write_text(json.dumps(data))
    monkeypatch.setenv(memory.ENV_NAME, str(path))
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    memory._load_memory.cache_clear()
    payload = memory.cross_campaign_memory_for_prompt()
    text = json.dumps(payload)
    assert 'SU per worker' not in text and 'SU/GPU-h remains' not in text and ('helical sites' in text)
    assert {r['path'] for r in payload['presentation_contract']['su_primacy_removed']} == {'stable_core.allocation_prior[0].text', 'contextual_design_memory[0].text'}

def test_modern_proton_receipt_must_name_its_solver_profile(tmp_path, monkeypatch):
    from trex.execution import campaign_runtime as runtime
    from trex.tests.fixtures.methods_registry_and_resolver import make_adapter
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    adapter = make_adapter(tmp_path, monkeypatch=monkeypatch, modern=True, families=[runtime.PROTON_FAMILY])
    entry = adapter.config['campaign']['capabilities'][runtime.PROTON_FAMILY]
    receipt = json.loads(Path(entry['qualification_receipt']).read_text())
    receipt.pop('solver_profile_sha256', None)
    Path(entry['qualification_receipt']).write_text(json.dumps(receipt))
    from trex.af2_observation import file_sha256
    entry['qualification_sha256'] = file_sha256(Path(entry['qualification_receipt']))
    from trex.capability_registry import default_registry
    cap = runtime._proton_capability(adapter, default_registry(), entry)
    assert cap['executable'] is False and 'solver_profile_sha256' in cap['unavailable_reason']

def test_paired_groups_and_plans_show_tokens_mechanism_and_modern_sign_rule(modern):
    context = growth.build_context(**growth_scale())
    for plan in context["proton_plans"]:
        authority = plan["proton_execution"]
        authority["request"]["solver_profile"] = authority["solver_profile_id"]
        authority["request"]["families"] = [authority["family"]]
    context["context_sha256"] = digest({k: v for k, v in context.items() if k != "context_sha256"})
    view = prompt_view(context)
    groups = view['paired_proton_groups']
    assert 'neutral/deprotonated' in groups['selective_energy_sign_rule']['low_pH_OFF']
    assert 'LOWER selective_energy' in SIGN_RULES['low_pH_OFF']
    group = groups['items'][0]
    assert group['center_tokens'] == [{'family': 'H', 'target': 'HIS-S', 'comparison': ['HIS-P']}]
    assert group['mechanism_hypothesis'] == 'deprotonated_center_preference_in_fixed_complex_context'
    plan = view['proton_plans']['items'][0]
    assert plan['center_tokens'][0]['target'] in {'HIS-S', 'ASP-D', 'GLU-D'}
    assert 'proton_execution' not in plan and plan['desired_direction'] == 'low_pH_OFF'

def _identical_trimer(tmp_path, *, proof):
    from trex.tests.fixtures.observation_structures import binder, trimer, write_pdb
    author = list(range(6, 6 + len('ARNDEQKHILMFST')))
    source = {**trimer(numbers=author), 'D': binder()}
    predicted = {**trimer(), 'D': binder()}
    inp = write_pdb(tmp_path / 'af2_input.pdb', source)
    pred = write_pdb(tmp_path / 'pred.pdb', predicted)
    report = {'input_pdb': str(inp), 'target_chain': 'A,B,C', 'binder_chain': 'D'}
    if proof:
        report['metric_scope'] = {'physical_export_lengths': [14, 14, 14, 8]}
    return (report, pred)

@pytest.mark.parametrize('proof', [True, False])
def test_identical_modern_subunits_map_only_with_runner_segment_order_proof(tmp_path, proof):
    from trex.af2_chain_identity import ChainIdentityError, resolve_prediction_chains, resolve_target_residue_numbering
    from trex.af2_segment_numbering import segment_order_numbering
    (report, pred) = _identical_trimer(tmp_path, proof=proof)
    chain_map = resolve_prediction_chains(report, pred, report_dir=tmp_path)
    with pytest.raises(ChainIdentityError, match='Ambiguous'):
        resolve_target_residue_numbering(report, pred, report_dir=tmp_path, chain_map=chain_map)
    if not proof:
        with pytest.raises(ChainIdentityError, match='No runner segment-order proof'):
            segment_order_numbering(report, pred, report_dir=tmp_path, chain_map=chain_map)
        return
    numbering = segment_order_numbering(report, pred, report_dir=tmp_path, chain_map=chain_map)
    assert numbering['A6'] == 'A1' and numbering['C19'] == 'C14' and (len(numbering) == 42)
    wrong = {**report, 'metric_scope': {'physical_export_lengths': [14, 13, 15, 8]}}
    with pytest.raises(ChainIdentityError):
        segment_order_numbering(wrong, pred, report_dir=tmp_path, chain_map=chain_map)

def test_af2_runner_provenance_covers_chain_identity_source():
    """Chain identity is bound by the current evaluator's source fingerprint."""
    import hashlib
    from trex import af2_observation
    source = Path(af2_observation.__file__).parent / "af2_chain_identity.py"
    recorded = af2_observation.evaluator_runner_files()
    assert recorded[source.name] == hashlib.sha256(source.read_bytes()).hexdigest()
