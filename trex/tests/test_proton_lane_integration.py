"""Cross-package seams (tranche actions, prompt context, Proton registry, public path).

They are tested as failure boundaries. CPU-only fixtures. Foldseek and the Proton registry's paired evidence are stubbed
only at their provider boundary; the root provider and tau status run unchanged. No GPU, predictor or LLM provider is used.
"""
from trex.decision_rule_profiles import a5x_decision_rules
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
from trex import campaign_contract
from trex.archive import Archive
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import ActionRejected
from trex.execution.tranches import ReservationRejected
from trex.identity import RecordRef, digest, molecule_key
from trex.planner import _materialize_cards, _validate_schema
from trex.proton.contracts import STAGE_A_MAX_PARENTS, arm_key, paired_arms
from trex.schemas import HypothesisCard, ResultRecord, to_jsonable
from trex.structural_roots import POOL_SCOPE, as_record_ref, ledger_binder_chains, root_clusters
from trex.tests.fixtures.campaign_control import campaign, card
from trex.tests.fixtures.proton_admission import ph_ledger
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.structural_roots_supply_and_pools import _stub_clusters
ROOT = Path(__file__).resolve().parents[2]
ARCH = '6f0c1b6e-6d0b-4a39-9c39-1d4f4d2a5a01'

def stage_launch(name, *, parent, family='H', identity=True):
    group = digest(['group', name])
    contract = {'comparison_group_id': group, 'design_keys': [arm_key(group, a) for a in paired_arms()], 'cpu_cap_core_h': 0.04}
    if identity:
        contract.update(stage='A' if '+' not in family else 'B', family=family, origin_parent_key=parent)
    return {'candidate_id': name, 'native_cap_gpu_h': 0.01, 'lease_expires_at': time.time() + 600, 'paired_contract': contract}

def test_historical_paired_format_preserves_identity_without_stage_caps(tmp_path):
    for extra in (stage_launch('fifth', parent='p5'), stage_launch('same_parent', parent='p0'), stage_launch('mixed_first', parent='p9', family='H+D')):
        folder = tmp_path / extra['candidate_id']
        folder.mkdir()
        ledger = ph_ledger(folder)
        first = [stage_launch(f'a{i}', parent=f'p{i}') for i in range(4)]
        ledger.reserve_wave(request_id='five', launches=[*first, extra])
        assert len(ledger.read()['batches']) == 5
        assert ledger.read()['batches'][extra['candidate_id']]['pilot_budget_receipt']['stage_admission']['allowed']
    invalid = tmp_path / 'invalid'
    invalid.mkdir()
    ledger = ph_ledger(invalid)
    with pytest.raises(ValueError, match='paired_contract_lacks_stage_identity'):
        ledger.reserve_wave(request_id='invalid', launches=[stage_launch('invalid', parent=None, identity=False)])
    assert not ledger.read()['batches']
OVER_CAP = 'canonical_edit_cap_exceeded'

def over_cap_arm(ledger, key, n=99):
    from trex.identity import archive_uuid
    return {'design_key': key, 'inadmissible_reason': OVER_CAP, 'native_receipt_sha256': digest(['receipt', n]), 'source_ref': RecordRef(archive_uuid(ledger.root), 'result', f'over_cap_{n}', digest(n)).to_dict(), 'molecule_key': molecule_key('ACDEFGHIKLMNPQRSTVWY')}

def seven_L_one_over_cap(tmp_path):
    from trex.tests.fixtures.proton_admission import paired_launch
    from trex.tests.fixtures.sequence_tranches import drain, row
    ledger = ph_ledger(tmp_path)
    keys = paired_launch(ledger)['design_keys']
    ledger.offer('ph', rows=[{**row(ledger, i), 'design_key': key} for (i, key) in enumerate(keys[:7])])
    ledger.charge_generation('ph', cumulative_gpu_h=0.02, cumulative_cpu_core_h=0.08, final=True, full_launch_evaluation=a5x_decision_rules())
    drain(ledger)
    return (ledger, keys)

def test_recorded_inadmissible_arm_is_terminal_never_complete_L(tmp_path):
    from trex.tests.fixtures.sequence_tranches import reserve, row
    (ledger, keys) = seven_L_one_over_cap(tmp_path)
    summary = ledger.summary()['batches']['ph']
    assert summary['paired_missing_design_keys'] == [keys[7]] and (not summary['paired_canonical_evaluation_complete'])
    arm = over_cap_arm(ledger, keys[7])
    ledger.record_paired_inadmissible('ph', arms=[arm])
    summary = ledger.summary()['batches']['ph']
    assert summary['paired_canonical_evaluation_complete'] and summary['paired_missing_design_keys'] == []
    assert summary['paired_inadmissible_design_keys'] == [keys[7]]
    state = ledger.read()
    assert len(state['obligations']) == 7 and summary['valid_canonical_evaluation_complete'] == 7
    assert arm['molecule_key'] not in state['claims']
    assert state['batches']['ph']['paired_inadmissible'][keys[7]]['inadmissible_reason'] == OVER_CAP
    revision = state['revision']
    ledger.record_paired_inadmissible('ph', arms=[arm])
    assert ledger.read()['revision'] == revision
    for (change, match) in (({'inadmissible_reason': 'other'}, 'changed'), ({'design_key': keys[0]}, 'both an L final'), ({'design_key': digest('foreign')}, 'outside'), ({'inadmissible_reason': ''}, 'reason')):
        with pytest.raises(ValueError, match=match):
            ledger.record_paired_inadmissible('ph', arms=[{**arm, **change}])
    with pytest.raises(ValueError, match='never becomes an L final'):
        ledger.offer('ph', rows=[{**row(ledger, 9), 'design_key': keys[7]}])
    assert ledger.read()['revision'] == revision
    reserve(ledger, 'core')
    with pytest.raises(ValueError, match='paired blocks only'):
        ledger.record_paired_inadmissible('core', arms=[arm])

def test_question_receipt_completes_with_recorded_inadmissible_arm(tmp_path):
    (ledger, keys) = seven_L_one_over_cap(tmp_path)
    from trex.identity import archive_uuid
    origin=archive_uuid(ledger.root)
    source=HypothesisCard('h1',0,'Inspect every admitted paired arm.',['evidence'])
    source_ref=RecordRef(origin,'hypothesis','h1',digest(to_jsonable(source))).to_dict()
    ledger._mutate('fixture_approval', {}, lambda s: s['batches']['ph'].update(approved_candidate={'hypothesis_refs':[source_ref]}))
    adapter = SimpleNamespace(ledger=ledger,origin=origin,config={'campaign': {'observation_protocols': {'canonical_af2_binder_aligned': {'kind':'af2_refold','qualified':True,'executable':True,'status':'qualified'}}}})
    hypothesis = SimpleNamespace(hypothesis_id='h1', requested_observations=[{'request_id': 'q1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_binder_aligned', 'input_role': 'generated_descendants'}])
    before = runtime.question_receipts(adapter, hypothesis)[0]
    assert before['status'] == 'incomplete' and before['paired_inadmissible_design_keys'] == []
    ledger.record_paired_inadmissible('ph', arms=[over_cap_arm(ledger, keys[7])])
    after = runtime.question_receipts(adapter, hypothesis)[0]
    assert after['status'] == 'complete' and after['paired_inadmissible_design_keys'] == [keys[7]]
    assert len(after['obligation_ids']) == len(after['receipt_refs']) == 7

def test_observe_generation_records_only_verified_inadmissible_endpoints(bridge, tmp_path):
    from trex.af2_observation import file_sha256
    (controller, candidate, _) = bridge
    group = digest('over-cap-block')
    keys = [arm_key(group, a) for a in paired_arms()]
    controller.ledger._mutate('fixture_paired_block', {}, lambda s: s['batches']['g'].update(admission_mode='paired_block', paired_group_id=group, paired_design_keys=keys, charged_cpu_core_h=0.0, cpu_cap_core_h=0.4))
    proton = replace(candidate, method_family='proton_pottsmpnn_redesign', intent_contract={'proton_execution': {'request': {'cpu_threads': 4}}})
    sequence = 'ACDEFGHIKLMNPQRSTVWY'

    def endpoint(rid, key, *, receipt_status='inadmissible', bound=True):
        path = tmp_path / f'{rid}.json'
        path.write_text(json.dumps({'status': receipt_status, 'design_key': key, 'inadmissible_reason': OVER_CAP, 'canonical_sequence': sequence}))
        controller.archive.append(ResultRecord(rid, [candidate.candidate_id], controller.target.target_id, 'proton_pottsmpnn_redesign',  {},   0.0, 'ok', {'native_stage': 'terminal_solver_endpoint_inadmissible', 'proton_arm_status': 'inadmissible', 'proton_design_key': key, 'comparison_group_id': group, 'inadmissible_reason': OVER_CAP, 'binder_sequence': sequence, 'evaluation_status': 'not_admitted_inadmissible'}, {'proton_receipt': str(path), 'proton_receipt_sha256': file_sha256(path) if bound else digest('other')}))
    endpoint('over_cap', keys[7])
    endpoint('changed_receipt', keys[6], bound=False)
    endpoint('receipt_says_complete', keys[5], receipt_status='complete')
    controller.observe_generation(proton, cumulative_gpu_h=0.001, final=True)
    state = controller.ledger.read()
    summary = controller.ledger.summary()['batches']['g']
    assert summary['paired_inadmissible_design_keys'] == [keys[7]]
    assert {keys[5], keys[6]} <= set(summary['paired_missing_design_keys']) and (not summary['paired_canonical_evaluation_complete'])
    reasons = [v['reason'] for v in state['batches']['g']['invalid_finals'].values()]
    assert len(reasons) == 2 and all((r.startswith('inadmissible_endpoint_unverified') for r in reasons))
    assert not state['obligations']
    controller.observe_generation(proton, cumulative_gpu_h=0.001, final=True)
    assert controller.ledger.read()['revision'] == state['revision']

@pytest.fixture
def ph_adapter(campaign):
    (adapter, evidence) = campaign
    adapter.ledger.configure_ph({'gpu_h': 0.5, 'cpu_core_h': 8.0, 'total_cpu_core_h': 16.0, 'max_gpu_fraction': 0.1}, L_cpu_threads=4)
    adapter.config = {**adapter.config, 'proton': {'limits': {}, 'L_cpu_threads': 4, 'release_unused_if_no_eligible_parent_after_gpu_h': 0.0}}
    return (adapter, evidence)
QUALIFIED = {'qualification_status': 'qualified', 'availability': 'available', 'executable': True}

def ph_context(evidence, *, supply='absent', lane_status='available', cap=QUALIFIED, plans=(), pilot=None):
    parent_supply = {'lane_status': lane_status, 'lane_reasons': [] if lane_status == 'available' else ['parent_admission: ValueError: fixture'], 'pilot_budget': pilot}
    if supply != 'absent':
        parent_supply['supply_summary'] = supply
        parent_supply['admissions'] = []
    return {**evidence.task_context, 'capabilities': {'proton_pottsmpnn_redesign': cap}, 'proton_plans': list(plans), 'parent_supply': parent_supply}
MEASURED_ZERO = {'PH_admissible_parents': {'value': 0, 'status': 'measured', 'by_admission_status': {'review_required': 0}}}

@pytest.mark.parametrize('supply,pilot', [('absent', {'status': 'no_eligible_parent', 'reason': 'no PH-admissible parent'}), (None, {'status': 'no_eligible_parent'}), ({'PH_admissible_parents': {'value': None, 'status': 'unknown', 'reason': 'parent_admission_failed'}}, {'status': 'no_eligible_parent'}), ({'PH_admissible_parents': {'value': None, 'status': 'unknown'}}, {'status': 'unknown'}), ({'PH_admissible_parents': {'value': 0, 'status': 'unknown'}}, {'status': 'no_eligible_parent'}), ({'PH_admissible_parents': {'value': 2, 'status': 'measured'}}, {'status': 'measured'})])
def test_unknown_or_nonzero_eligible_parents_never_release(ph_adapter, supply, pilot):
    (adapter, evidence) = ph_adapter
    assert adapter.review_ph_reservation(ph_context(evidence, supply=supply, pilot=pilot)) is None
    assert adapter.ledger.read().get('ph_reservation_release') is None

def test_measured_zero_releases_only_after_configured_threshold_and_without_plans(ph_adapter):
    (adapter, evidence) = ph_adapter
    context = ph_context(evidence, supply=MEASURED_ZERO, pilot={'status': 'no_eligible_parent'})
    assert adapter.review_ph_reservation({**context, 'proton_plans': [{'center_plan_id': 'x'}]}) is None
    proton = adapter.config['proton']
    adapter.config['proton'] = {k: v for (k, v) in proton.items() if k != 'release_unused_if_no_eligible_parent_after_gpu_h'}
    assert adapter.review_ph_reservation(context) is None
    adapter.config['proton'] = {**proton, 'release_unused_if_no_eligible_parent_after_gpu_h': 1.0}
    assert adapter.review_ph_reservation(context) is None
    adapter.config['proton'] = proton
    release = adapter.review_ph_reservation(context)
    assert release['reason'] == 'no_eligible_parent' and release['released_unused_gpu_h'] == pytest.approx(0.5)
    assert adapter.ledger.summary()['ph_reservation_release']['reason'] == 'no_eligible_parent'
CONFIGURATION_UNAVAILABLE = [None, {**QUALIFIED, 'executable': False, 'availability': 'unavailable', 'unavailable_class': 'configuration', 'unavailable_reason': 'plugin_not_loaded: TREX_BACKEND_PLUGINS lacks trex.proton.adapter:backend'}, {'qualification_status': 'qualification_only', 'executable': False, 'availability': 'unavailable', 'unavailable_class': 'configuration', 'unavailable_reason': 'not_executable: qualification_status=...'}, {'qualification_status': 'failed', 'executable': False}]
RECOVERABLE_UNAVAILABLE = [('unavailable', QUALIFIED), ('available', {**QUALIFIED, 'executable': False, 'availability': 'unavailable', 'unavailable_class': 'recoverable', 'unavailable_reason': 'not_executable: availability=unavailable, qualification_status=qualified'}), ('available', {'qualification_status': None, 'executable': False, 'availability': 'unavailable', 'unavailable_class': 'recoverable', 'unavailable_reason': 'qualification_or_runtime_drift: OSError: runtime file missing'})]
T0 = 1000000.0

def lane_context(evidence, cap=QUALIFIED, lane_status='available'):
    context = ph_context(evidence, supply=None, lane_status=lane_status, cap=cap)
    if cap is None:
        context['capabilities'] = {k: v for (k, v) in context['capabilities'].items() if k != 'proton_pottsmpnn_redesign'}
    return context

@pytest.mark.parametrize('cap', CONFIGURATION_UNAVAILABLE)
def test_configuration_unavailability_releases_immediately(ph_adapter, cap):
    (adapter, evidence) = ph_adapter
    adapter.config['proton'] = {'limits': {}, 'L_cpu_threads': 4}
    release = adapter.review_ph_reservation(lane_context(evidence, cap), now=T0)
    assert release['reason'] == 'lane_unavailable' and release['released_unused_gpu_h'] == pytest.approx(0.5)
    assert adapter.ledger.read().get('ph_lane_unavailable') is None

@pytest.mark.parametrize('lane_status,cap', RECOVERABLE_UNAVAILABLE)
def test_transient_lane_unavailability_keeps_the_reservation_by_default(ph_adapter, lane_status, cap):
    from trex.tests.fixtures.sequence_tranches import reserve
    (adapter, evidence) = ph_adapter
    adapter.config['proton'] = {'limits': {}, 'L_cpu_threads': 4}
    down = lane_context(evidence, cap, lane_status)
    revision = adapter.ledger.read()['revision']
    for elapsed in (0.0, 3600.0, 30 * 86400.0):
        assert adapter.review_ph_reservation(down, now=T0 + elapsed) is None
    state = adapter.ledger.read()
    assert state.get('ph_reservation_release') is None
    assert state['ph_lane_unavailable']['since'] == T0 and state['revision'] == revision + 3
    assert state['ph_lane_unavailable']['observations'] == 3
    assert adapter.ledger.summary()['ph_lane_unavailable']['since'] == T0
    with pytest.raises(ReservationRejected, match='ceiling'):
        reserve(adapter.ledger, 'core', native_cap_gpu_h=adapter.ledger.read()['total_gpu_h'] - 0.2)
    assert adapter.review_ph_reservation(lane_context(evidence), now=T0 + 31 * 86400.0) is None
    state = adapter.ledger.read()
    assert state['ph_lane_unavailable'] is None and state.get('ph_reservation_release') is None
    assert state['ph_lane_unavailable_history'][-1]['until'] == T0 + 31 * 86400.0

def test_recoverable_unavailability_releases_only_after_configured_persistence(ph_adapter):
    (adapter, evidence) = ph_adapter
    adapter.config['proton'] = {'limits': {}, 'L_cpu_threads': 4, 'release_on_lane_unavailable_after_s': 600.0, 'release_on_lane_unavailable_max_gap_s': 700.0}
    (down, up) = (lane_context(evidence, lane_status='unavailable'), lane_context(evidence))
    assert adapter.review_ph_reservation(down, now=T0) is None
    assert adapter.review_ph_reservation(down, now=T0 + 599.0) is None
    assert adapter.review_ph_reservation(up, now=T0 + 599.5) is None
    assert adapter.review_ph_reservation(down, now=T0 + 700.0) is None
    assert adapter.ledger.read()['ph_lane_unavailable']['since'] == T0 + 700.0
    assert adapter.review_ph_reservation(down, now=T0 + 1299.0) is None
    release = adapter.review_ph_reservation(down, now=T0 + 1300.0)
    assert release['reason'] == 'lane_unavailable' and release['released_unused_gpu_h'] == pytest.approx(0.5)
    assert adapter.review_ph_reservation(down, now=T0 + 9999.0) is None

def test_campaign_stop_releases_during_transient_unavailability(ph_adapter):
    from trex.execution.control_actions import apply_actions
    from trex.tests.fixtures.campaign_control import action
    (adapter, evidence) = ph_adapter
    adapter.config['proton'] = {'limits': {}, 'L_cpu_threads': 4}
    assert adapter.review_ph_reservation(lane_context(evidence, lane_status='unavailable'), now=T0) is None
    assert adapter.ledger.read()['ph_lane_unavailable']['since'] == T0
    context = runtime.project(adapter, replace(evidence, task_context={}))
    current = replace(evidence, task_context=context)
    stop = action(current, None, verb='stop', kind='campaign', local=adapter.target.target_id)
    result = apply_actions(adapter, context, [stop], [], decision_id='stop')
    assert result.responses[stop['request_id']]['ph_reservation_release']['reason'] == 'generation_stopped'

def test_proton_capability_types_its_unavailability(campaign, tmp_path, monkeypatch):
    """The capability classes of Proton unavailability: drift and a plugin missing from the
    process environment are recoverable; an unqualified receipt is configuration."""
    from trex.af2_observation import file_sha256
    from trex.proton.profiles import FROZEN_SHA256, campaign_profile
    (adapter, _) = campaign
    runtime_file = tmp_path / 'proton_runtime.bin'
    runtime_file.write_text('runtime')
    profile = campaign_profile(getattr(adapter, 'observation_profile', 'canonical_af2_target_aligned'), adapter.config.get('proton'))

    def receipt(status):
        path = tmp_path / f'qualification_{status}.json'
        path.write_text(json.dumps({'schema': 'trex.method-qualification.v1', 'method_family': runtime.PROTON_FAMILY, 'target_profile_sha256': digest(adapter.target_profile), 'evaluator_profile_sha256': digest(adapter.evaluator), 'runtime_files': {str(runtime_file): file_sha256(runtime_file)}, 'status': status, 'scope': 'fixture', 'native_parameters': {}, 'output_bound_semantics': {}, 'control_support': None, 'solver_profile_sha256': FROZEN_SHA256[profile['profile_id']]}))
        return {'qualification_receipt': str(path), 'qualification_sha256': file_sha256(path)}
    plugin = SimpleNamespace(availability='available', runtime_bucket_id='fixture', default_operator_id='proton', default_lane_id='ph_paired_pilot', default_cost_class='diagnostic')
    (with_plugin, without_plugin) = ({runtime.PROTON_FAMILY: plugin}, {})
    assert runtime._proton_capability(adapter, with_plugin, receipt('qualified'))['unavailable_class'] is None
    unqualified = runtime._proton_capability(adapter, with_plugin, receipt('failed'))
    assert (unqualified['availability'], unqualified['unavailable_class']) == ('unavailable', 'configuration')
    missing = runtime._proton_capability(adapter, without_plugin, receipt('qualified'))
    assert missing['unavailable_class'] == 'recoverable' and missing['unavailable_reason'].startswith('plugin_not_loaded')
    config = receipt('qualified')
    runtime_file.unlink()
    drift = runtime._proton_capability(adapter, with_plugin, config)
    assert drift['unavailable_class'] == 'recoverable' and 'qualification_or_runtime_drift' in drift['unavailable_reason']
    runtime_file.write_text('runtime')
    assert runtime._proton_capability(adapter, with_plugin, config)['executable']

def test_no_plan_yet_is_not_lane_unavailability(ph_adapter):
    (adapter, evidence) = ph_adapter
    adapter.config['proton'] = {'limits': {}, 'L_cpu_threads': 4}
    cap = {**QUALIFIED, 'executable': False, 'unavailable_reason': 'no_registered_unreserved_center_plan'}
    assert adapter.review_ph_reservation(ph_context(evidence, supply=MEASURED_ZERO, cap=cap)) is None

from trex.tests.fixtures.proton_lane_integration import (  # noqa: F401
    wp_d_group,
    observation_card,
    with_protocols,
)


def test_lane_projection_reaches_both_roles(campaign):
    from trex import planner, supervisor
    (_, evidence) = campaign
    context = dict(evidence.task_context)
    admissions = [{'parent_key': digest(['parent', i]), 'status': 'admissible' if i == 0 else 'review_required', 'tier': 'PH-P1', 'geometry': 'review_required', 'reasons': [], 'lineage': 'campaign_de_novo_root', 'root_cluster': None, 'registration_id': None} for i in range(20)]
    context['parent_supply'] = {**context['parent_supply'], 'lane_status': 'available', 'lane_reasons': [], 'supply_summary': {'PH_admissible_parents': {'value': 1, 'status': 'measured'}, 'pilot_coverage_shortfall': {'parents': {'value': 3, 'status': 'measured'}, 'root_clusters': {'value': None, 'status': 'unknown'}, 'status': 'unknown'}}, 'admission_counts': {'admissible': 1, 'review_required': 19}, 'admissions': admissions, 'pilot_budget': {'status': 'measured', 'admissible_blocks': 3, 'budget_grant': False}, 'unavailable_registry_items': [{'kind': 'center_plan', 'reason': f'r{i}'} for i in range(20)]}
    unavailable = {'comparison_group_id': digest('broken'), 'center_plan_id': digest('broken'), 'status': 'unavailable', 'reason': 'ValueError: Paired source row changed', 'arms': [], 'coverage': {'paired_canonical_evaluation_complete': False}, 'expansion_enabled': False}
    context['paired_proton_groups'] = [wp_d_group(), unavailable]
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    current = replace(evidence, task_context=context)
    views = [json.loads(planner.build_user_prompt(current, [], []))['task_context'], json.loads(supervisor.build_user_prompt(current, [], []))['task_context']]
    assert views[0] == views[1]
    supply = views[0]['parent_supply']
    assert supply['lane_status'] == 'available' and supply['lane_reasons'] == []
    assert 'supply_summary' not in supply and supply['status_bearing_supply'] == 'task_context.supply_signals'
    assert supply['admission_counts'] == {'admissible': 1, 'review_required': 19}
    assert supply['pilot_budget']['admissible_blocks'] == 3
    assert supply['admissions']['total'] == 20 and supply['admissions']['protected_shown'] == 1
    assert admissions[0] in supply['admissions']['items']
    assert supply['unavailable_registry_items']['total'] == 20 and supply['unavailable_registry_items']['shown'] == 16
    assert 'lane_projection_meaning' in supply
    groups = views[0]['paired_proton_groups']['items']
    group = next((g for g in groups if g.get('stage') == 'A'))
    for key in ('tau_status', 'stage', 'desired_direction', 'solver_profile_id'):
        assert group[key] == wp_d_group()[key]
    assert {'expansion_eligibility', 'child_geometry', 'inadmissible_reason'} <= set(group['arms'][7])
    assert group['arms'][7]['inadmissible_reason'] == 'canonical_edit_cap_exceeded'
    assert all(('debug_internal' not in arm for arm in group['arms']))
    broken = next((g for g in groups if g['comparison_group_id'] == digest('broken')))
    assert broken['status'] == 'unavailable' and 'row changed' in broken['reason']

def test_registry_fields_reach_both_roles_bounded(campaign):
    from trex import planner, supervisor
    (_, evidence) = campaign
    context = dict(evidence.task_context)
    unavailable = [{'kind': 'center_plan', 'center_plan_id': f'p{i}', 'stale': i % 3 == 0, 'reservation_status': 'already_reserved' if i == 0 else 'unreserved', 'reason': 'PlanStale: x'} for i in range(20)]
    pilot = {'status': 'measured', 'pilot_status': 'reduced_whole_blocks', 'existing_stage_A_blocks_in_ledger': 2, 'new_blocks_to_reserve': 4, 'admissible_blocks': 3, 'budget_grant': False}
    context['capabilities'] = {**context['capabilities'], 'proton_pottsmpnn_redesign': {'qualification_status': 'qualified', 'executable': False, 'availability': 'unavailable', 'unavailable_reason': 'qualification_or_runtime_drift: OSError: missing', 'unavailable_class': 'recoverable', 'native_parameters': {'x': 1}}}
    context['parent_supply'] = {**context['parent_supply'], 'lane_status': 'available', 'lane_reasons': [], 'PH_admissible_parent_count': 2, 'PH_admissible_parent_count_source': 'canonical_L_admission_supply_summary', 'registered_admissible_parent_count': 1, 'pilot_budget': pilot, 'unavailable_registry_items': unavailable, 'retired_center_plans': [{'center_plan_id': f'r{i}', 'reason': 'stale_source', 'retired_at': i} for i in range(20)], 'stage_A_preparation': {'enabled': True, 'reason': None, 'jobs_total': 20, 'jobs': [{'job_id': f'j{i}', 'status': 'finished'} for i in range(20)]}}
    context['context_sha256'] = digest({k: v for (k, v) in context.items() if k != 'context_sha256'})
    current = replace(evidence, task_context=context)
    views = [json.loads(planner.build_user_prompt(current, [], []))['task_context'], json.loads(supervisor.build_user_prompt(current, [], []))['task_context']]
    assert views[0] == views[1]
    supply = views[0]['parent_supply']
    assert 'PH_admissible_parent_count' not in supply and 'PH_admissible_parent_count_source' not in supply
    assert supply['registered_admissible_parent_count'] == 1
    assert {k: supply['pilot_budget'][k] for k in ('pilot_status', 'existing_stage_A_blocks_in_ledger', 'new_blocks_to_reserve')} == {'pilot_status': 'reduced_whole_blocks', 'existing_stage_A_blocks_in_ledger': 2, 'new_blocks_to_reserve': 4}
    items = supply['unavailable_registry_items']
    assert items['total'] == 20 and items['shown'] == 17 and (items['protected_shown'] == 1)
    assert unavailable[0] in items['items']
    assert items['stale_total'] == 7 and all(('stale' in item for item in items['items']))
    assert supply['retired_center_plans']['total'] == 20 and supply['retired_center_plans']['shown'] == 16
    assert supply['stage_A_preparation']['jobs']['shown'] == 16 and supply['stage_A_preparation']['jobs_total'] == 20
    assert supply['lane_capability'] == {'qualification_status': 'qualified', 'executable': False, 'availability': 'unavailable', 'unavailable_reason': 'qualification_or_runtime_drift: OSError: missing', 'unavailable_class': 'recoverable'}
    for key in ('stale', 'retired_center_plans', 'stage_A_preparation', 'lane_capability'):
        assert key in supply['lane_projection_meaning']

def test_supply_signals_consume_supply_summary_shape():
    from trex.decision_memory import normalize_ph_supply
    from trex.proton.registry import supply_from_entries
    entries = [{'status': 'admissible', 'tier': 'PH-P1', 'root_cluster': 'c1'}, {'status': 'admissible', 'tier': 'PH-P0', 'root_cluster': 'c2'}, {'status': 'review_required', 'tier': 'PH-P1', 'root_cluster': None}]
    summary = supply_from_entries(entries, object(), {'spent_gpu_h': 3.0, 'revision': 4})
    out = normalize_ph_supply(summary)
    assert out['PH_admissible_parents'] == {'value': 2, 'status': 'measured'}
    assert out['PH_admissible_distinct_roots'] == {'value': 2, 'status': 'measured'}
    assert out['pilot_coverage_shortfall']['status'] == 'unknown'
    assert out['cost_gpu_h_per_new_eligible_root'] == {'value': 1.5, 'status': 'measured'}
    unknown_roots = normalize_ph_supply(supply_from_entries(entries, None, {'spent_gpu_h': 3.0}))
    assert unknown_roots['PH_admissible_parents']['status'] == 'measured'
    for key in ('PH_admissible_distinct_roots', 'pilot_coverage_shortfall', 'cost_gpu_h_per_new_eligible_root'):
        assert unknown_roots[key]['status'] == 'unknown' and unknown_roots[key]['value'] is None
    assert unknown_roots['pilot_coverage_shortfall']['reason'] == 'missing_or_invalid_provider_value'

def write_design(path, *, shift=0.0, binder='D'):
    rows = [(c, n, (30.0 * k + 3.8 * n + shift, 0.0, 0.0)) for (k, c) in enumerate('ABC') for n in (1, 2)]
    rows += [(binder, n, (0.0, 20.0 + 3.8 * n + shift, 0.0)) for n in (1, 2, 3)]
    path.write_text(''.join((f'ATOM  {i:5d}  CA  ALA {c}{n:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C  \n' for (i, (c, n, (x, y, z))) in enumerate(rows, 1))) + 'END\n')
    return path

def test_root_lookup_contract_is_one_typed_ref_form(tmp_path, monkeypatch):
    design = write_design(tmp_path / 'root.pdb')
    row = ResultRecord('root', ['cand'], 't', 'complexa_beam',  {},   0.1, 'ok', {'binder_chain': 'D'}, {'pdb_path': str(design)})
    _stub_clusters(monkeypatch, {'root': 'foldseek:root'})
    roots = root_clusters([row], target_id='t', archive_id=ARCH, generator_families={'complexa_beam'}, target_chains=('A', 'B', 'C'), binder_chain_id='')
    ref = RecordRef(ARCH, 'result', 'root', digest(to_jsonable(row)))
    cluster = f'{POOL_SCOPE}/foldseek:root'
    assert roots.cluster_of(ref) == roots.cluster_of(ref.to_dict()) == cluster
    assert roots.cluster_of({**ref.to_dict(), 'citation_key': ref.key}) == cluster
    assert roots.cluster_of('root') is None
    assert roots.cluster_of({'local_id': 'root'}) is None and as_record_ref({'archive_id': ARCH}) is None
    from trex.proton.registry import _cluster
    assert _cluster(roots, ref.to_dict()) == cluster and _cluster(None, ref.to_dict()) is None

def test_ledger_binder_chains_drop_conflicts_and_foreign_namespaces():
    ref = RecordRef(ARCH, 'result', 'r', digest('r')).to_dict()
    row = {'source_ref': ref, 'frozen_input': {'file_sha256': digest('x'), 'chain_map': {'binder_chain': 'D'}}}
    state = {'batches': {'b': {'final_rows': [row]}}}
    assert ledger_binder_chains(state, ARCH)['r']['binder_chain'] == 'D'
    assert ledger_binder_chains(state, '00000000-0000-0000-0000-000000000001') == {}
    conflict = {'source_ref': ref, 'frozen_input': {'file_sha256': digest('y'), 'chain_map': {'binder_chain': 'D'}}}
    assert ledger_binder_chains({'batches': {'b': {'final_rows': [row]}, 'c': {'final_rows': [conflict]}}}) == {}

def test_controller_lane_and_supply_signals_use_the_same_root_call(campaign, monkeypatch):
    import trex.structural_roots as structural_roots
    from trex.structural_roots import adapter_root_clusters
    (adapter, _) = campaign
    seen = []
    monkeypatch.setattr(structural_roots, 'root_clusters', lambda archive, **kw: seen.append(kw) or 'map')
    assert runtime._root_map(adapter) == ('map', None)
    assert adapter_root_clusters(adapter) == 'map'
    assert seen[0] == seen[1]
    assert seen[0]['archive_id'] == adapter.origin and seen[0]['target_id'] == adapter.target.target_id
    assert seen[0]['target_pdb'] == adapter.target_pdb and seen[0]['target_chains'] == tuple(adapter.target.chain_ids)

def _other_floor(manifest):
    return {**manifest, 'absolute_floor': {**manifest['absolute_floor'], 'pLDDT_min': 70}}

def _tamper_receipt(campaign):
    from trex.proton import calibration as cal
    manifest = json.loads((cal.tau_root(campaign.root) / 'freeze_manifest.json').read_text())
    path = Path(manifest['calibration_receipt'])
    path.write_text(json.dumps({**json.loads(path.read_text()), 'cost': {'gpu_h': 9.0}}))

def _tamper_tau(campaign):
    from trex.proton import calibration as cal
    path = cal.tau_root(campaign.root) / 'freeze_manifest.json'
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, 'tau': {**manifest['tau'], 'pLDDT': 50.0}}))

def hypothesis(profile, changes):
    return HypothesisCard(hypothesis_id='h', tick_created=0, evidence_refs=[], intent='structural_improvement', description='claim', proposals=[{'method_family': family, 'config_delta': {}.get(family, {})} for family in ['proteinmpnn_redesign']])

def test_unexecutable_observation_is_rejected_at_build_with_a_typed_receipt(campaign, monkeypatch):
    (_, evidence) = campaign
    evidence = with_protocols(evidence, {'mouse_v1': {'kind': 'mouse_refold', 'qualified': True}, 'r_unqualified': {'kind': 'complex_prediction', 'qualified': False, 'registered': True}})
    row_ref = evidence.task_context['input_rows'][0]['ref']
    good = observation_card(evidence, [{'request_id': 'q1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_role': 'generated_descendants'}])
    cases = {'unregistered_protocol': [{'request_id': 'm', 'kind': 'mouse_refold', 'protocol_id': 'mouse_v1', 'input_ref': row_ref}], 'unqualified_protocol': [{'request_id': 'r', 'kind': 'complex_prediction', 'protocol_id': 'r_unqualified', 'input_ref': row_ref}], 'protocol_not_configured': [{'request_id': 'x', 'kind': 'mouse_refold', 'protocol_id': 'mouse_af2_refold', 'input_ref': row_ref}], 'input_form_not_executable:input_ref': [{'request_id': 'l', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_target_aligned', 'input_ref': row_ref}]}
    for (reason, observations) in cases.items():
        if reason.startswith('input_form_not_executable'):
            monkeypatch.setitem(campaign_contract.OBSERVATION_EXECUTION_PATHS, 'af2_refold', ('generated_descendants',))
        bad = replace(observation_card(evidence, observations), hypothesis_id='bad_' + reason.split(':')[0])
        (built, rejected) = campaign_contract.build_with_rejections([bad, good], evidence)
        assert [[source.local_id for source in c.hypothesis_refs] for c in built] == [[good.hypothesis_id]]
        assert len(rejected) == 1 and isinstance(rejected[0], ActionRejected)
        assert rejected[0].code == 'observation_unavailable' and rejected[0].details['observation_reason'] == reason
        assert rejected[0].subject_ref['kind'] == 'hypothesis' and rejected[0].subject_ref['local_id'] == bad.hypothesis_id
    table = campaign_contract.observation_protocol_view(evidence.task_context)
    assert {pid for (pid, entry) in table.items() if entry['executable']} == {'canonical_af2_target_aligned'}
    assert {pid: entry['unavailable_reason'] for (pid, entry) in table.items() if not entry['executable']} == {'mouse_v1': 'unregistered_protocol', 'r_unqualified': 'unqualified_protocol'}


@pytest.mark.parametrize('config,match', [({'evaluator_outage_consecutive_failures': 0}, 'evaluator_outage'), ({'evaluator_outage_consecutive_failures': True}, 'evaluator_outage'), ({'evaluator_outage_consecutive_failures': 2.0}, 'evaluator_outage'), ({'evaluator_outage_consecutive_failures': '2'}, 'evaluator_outage'), ({'proton': {'release_unused_if_no_eligible_parent_after_gpu_h': -1}}, 'release_unused'), ({'proton': {'release_unused_if_no_eligible_parent_after_gpu_h': float('nan')}}, 'release_unused'), ({'proton': {'release_unused_if_no_eligible_parent_after_gpu_h': '1'}}, 'release_unused'), ({'proton': {'release_on_lane_unavailable_after_s': -1}}, 'release_on_lane_unavailable'), ({'proton': {'release_on_lane_unavailable_after_s': float('inf')}}, 'release_on_lane_unavailable'), ({'proton': {'release_on_lane_unavailable_after_s': True}}, 'release_on_lane_unavailable')])
def test_open_policy_options_are_type_checked_at_init(bridge, tmp_path, config, match):
    from trex.execution.tranche_controller import TrancheController
    (controller, _, _) = bridge
    with pytest.raises(ValueError, match=match):
        TrancheController(Archive(tmp_path / 'other'), target=controller.target, target_pdb=controller.target_pdb, config={**controller.config, **config})
    assert not (tmp_path / 'other' / 'sequence_tranches.json').exists()

def test_outage_default_is_recorded_fail_closed_and_documented(bridge):
    from trex.execution.tranche_controller import CONFIG_OPTIONS, _config_options
    (controller, _, _) = bridge
    assert controller.ledger.read()['evaluator_outage_policy'] == {'consecutive_infrastructure_failures': 1, 'source': 'default_fail_closed'}
    _config_options({'evaluator_outage_consecutive_failures': 3, 'proton': {'release_unused_if_no_eligible_parent_after_gpu_h': 2.5, 'release_on_lane_unavailable_after_s': 1800}})
    docs = (ROOT / 'docs/running.md').read_text()
    for (key, option) in CONFIG_OPTIONS.items():
        assert f'`{key}`' in docs and option['default_source']

def test_proton_receipt_limitations_reach_the_capability_view(campaign, tmp_path):
    """The lane-level Proton capability carries its verified receipt's
    runtime_evidence/limitations like every other family (receipt_notes); absent fields stay absent."""
    from trex.af2_observation import file_sha256
    from trex.decision_context import compact_capability
    from trex.proton.profiles import FROZEN_SHA256, campaign_profile
    (adapter, _) = campaign
    profile = campaign_profile(getattr(adapter, 'observation_profile', 'canonical_af2_target_aligned'), adapter.config.get('proton'))
    plugin = SimpleNamespace(availability='available', runtime_bucket_id='fixture', default_operator_id='proton', default_lane_id='ph_paired_pilot', default_cost_class='diagnostic')

    def receipt(name, **notes):
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps({'schema': 'trex.method-qualification.v1', 'method_family': runtime.PROTON_FAMILY, 'target_profile_sha256': digest(adapter.target_profile), 'evaluator_profile_sha256': digest(adapter.evaluator), 'runtime_files': {}, 'status': 'qualified', 'scope': 'fixture', 'native_parameters': {}, 'output_bound_semantics': {}, 'control_support': None, 'solver_profile_sha256': FROZEN_SHA256[profile['profile_id']], **notes}))
        return {'qualification_receipt': str(path), 'qualification_sha256': file_sha256(path)}
    limitations = ['One strict parent; eight arms per center family.', 'Cross-node replay is unqualified.']
    cap = runtime._proton_capability(adapter, {runtime.PROTON_FAMILY: plugin}, receipt('noted', limitations=limitations, runtime_evidence={'wall_s': 12.0}))
    assert cap['executable'] and cap['limitations'] == limitations and (cap['runtime_evidence'] == {'wall_s': 12.0})
    assert compact_capability(cap)['limitations'] == limitations
    notes = runtime.capability_notes_row({runtime.PROTON_FAMILY: cap})['families'][runtime.PROTON_FAMILY]
    assert notes == {'limitations': limitations, 'runtime_evidence': {'wall_s': 12.0}}
    bare = runtime._proton_capability(adapter, {runtime.PROTON_FAMILY: plugin}, receipt('bare'))
    assert bare['executable'] and 'limitations' not in bare and ('runtime_evidence' not in bare)
    from trex.proton.geometry_admission import EXPLORATORY_POLICY as POLICY
    assert bare['parent_admission_policy'] is None and bare['desired_direction'] == profile['desired_direction']
    adapter.config = {**adapter.config, 'proton': {**(adapter.config.get('proton') or {}), 'geometry_admission_policy': POLICY}}
    assert runtime._proton_capability(adapter, {runtime.PROTON_FAMILY: plugin}, receipt('bare'))['parent_admission_policy'] == POLICY
