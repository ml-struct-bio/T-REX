"""LLM context and prompt bounds: dialogue budgets, a bounded core and prompt contents.

Synthetic fixtures only (trex.tests.fixtures.prompt_growth and the existing campaign
fixtures); no provider, GPU or network call, and no claim about model quality.
"""
from __future__ import annotations
import copy
import json
from unittest.mock import MagicMock
import pytest
from trex import campaign_contract, planner, supervisor
from trex.decision_context import LIMITS, core_view, prompt_view
from trex.execution import campaign_runtime as runtime
from trex.identity import digest
from trex.llm import role_dialogue as dialogue
from trex.llm.base import LLMResponse
from trex.llm.call_outcome import classify_call
from trex.llm.role_dialogue import ContextRequestError, chat
from trex.decision_dependencies import KEY as DEPENDENCY_KEY, MAX_BYTES as DEPENDENCY_MAX_BYTES
from trex.llm.context_packing import MAX_REQUEST_BYTES, encode, fixed_cost, pack, pack_request, request_bytes
from trex.llm.context_limits import context_limits as _structural_limits
STRUCTURAL_MAX_REQUEST_BYTES = _structural_limits("structural_campaign")["max_request_bytes"]
from trex.tests.fixtures import prompt_growth as growth
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401  (re-decision rewrites of (4)-63/64/65)
SMALL = dict(n_rows=120, n_decisions=10, n_failing=2, n_open=2, n_cards=8, n_groups=2, n_plans=4)
PRODUCTION = dict(n_rows=3000, n_decisions=50, n_failing=15, n_open=30, n_cards=50, n_groups=12, n_plans=40, n_admitted=4)
FINAL = {'abstain': True, 'confidence': 0.2, 'cards': [], 'rationale': 'decided from the presented context'}

@pytest.fixture
def modern(monkeypatch, tmp_path):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_CROSS_CAMPAIGN_MEMORY', raising=False)
    monkeypatch.setenv('TREX_LLM_AUDIT_DIR', str(tmp_path / 'inputs'))

def reply(obj, status='verified'):
    return LLMResponse(text=json.dumps(obj), usage={'resolved_model_status': status, 'resolved_models': ['fixture'], 'input_tokens': 1, 'output_tokens': 1})

def row_ref(name, row):
    return {'archive_id': growth.ARCHIVE, 'kind': 'result', 'local_id': name, 'row_sha256': digest(row)}

def rehash(context):
    context.pop('context_sha256', None)
    context['context_sha256'] = digest(context)
    return context

def planner_chat(context, client, *, cfg=None):
    evidence = growth.evidence(context)
    return chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, growth.active_cards(4), []), system_prompt=campaign_contract.system_prompt('planner'), cfg=cfg or planner.PlannerCallConfig(), create_client=lambda *a, **k: client, parse_json=planner._extract_json)

def test_control_review_dialogue_stops_before_the_earliest_running_lease(modern):
    import time
    context = growth.build_context(**SMALL)
    context['review_scope'] = 'existing_work_control_only'
    batch = next(iter(context['leases']))
    context['leases'][batch].update(dispatch_state='claimed', lease_expires_at=time.time() + 400, stop_requested=False)
    rehash(context)
    client = MagicMock()
    client.chat.return_value = reply(FINAL)
    (response, _) = planner_chat(context, client, cfg=planner.PlannerCallConfig(timeout_s=300))
    budget = response.usage['dialogue_budget']
    assert budget['lease_bound'] and 300 <= budget['dialogue_s'] <= 400 - dialogue.LEASE_MARGIN_S

def _bodies(scale, *, mutate=None):
    context = growth.build_context(**scale)
    if mutate:
        mutate(context)
        context.pop('context_sha256', None)
        context['context_sha256'] = digest(context)
    evidence = growth.evidence(context)
    (hypotheses, candidates) = growth.supervisor_inputs(context, families_per_card=4)
    return (context, {'planner': json.loads(planner.build_user_prompt(evidence, growth.active_cards(scale['n_cards']), [])), 'supervisor': json.loads(supervisor.build_user_prompt(evidence, hypotheses, candidates))})

def _max_dependency_evidence(body, system):
    trial = {**body, DEPENDENCY_KEY: {'rows': [{'ref': row_ref('big', {}), 'facts': {'log': 'x' * 60000}}]}}
    trial[DEPENDENCY_KEY]['rows'][0]['facts']['log'] += 'x' * (DEPENDENCY_MAX_BYTES - 8 - fixed_cost(trial, system))
    return trial

def _huge_notes(context):
    for cap in context['capabilities'].values():
        cap['runtime_evidence'] = {'summary': 's' * 3000, 'observations': [{'job_id': str(i), 'settings': 'q' * 300, 'worker_gpu_h': float(i), 'outcome': 'o' * 200} for i in range(8)]}
        cap['limitations'] = ['L' * 600 for _ in range(12)]

@pytest.mark.slow
@pytest.mark.parametrize('mutate', [None, _huge_notes], ids=['realistic_notes', '4kB_notes_12_limitations'])
def test_production_core_is_bounded_independent_of_receipt_notes(modern, mutate):
    STRUCTURAL_REDECISION_ROOM_BYTES = STRUCTURAL_MAX_REQUEST_BYTES - DEPENDENCY_MAX_BYTES
    (context, bodies) = _bodies(PRODUCTION, mutate=mutate)
    for (role, body) in bodies.items():
        system = campaign_contract.system_prompt(role)
        (_, core) = pack(body, system, max_bytes=STRUCTURAL_REDECISION_ROOM_BYTES)
        assert core['request_bytes'] <= STRUCTURAL_REDECISION_ROOM_BYTES
        assert core['transmitted_receipt']['last_step'] != 'core_emergency'
        (payload, receipt) = pack(_max_dependency_evidence(body, system), system)
        assert receipt['request_bytes'] <= STRUCTURAL_MAX_REQUEST_BYTES
        sent = json.loads(payload)['task_context']
        for cap in sent['methods'].values():
            assert len(encode(cap.get('receipt_notes') or {})) <= 400

@pytest.mark.slow
def test_core_caps_growing_lists_and_keeps_full_values_reachable(modern):
    (context, bodies) = _bodies(PRODUCTION)
    system = campaign_contract.system_prompt('planner')
    request = pack_request(_max_dependency_evidence(bodies['planner'], system), system, max_bytes=MAX_REQUEST_BYTES)
    core = json.loads(request['payload'])['task_context']
    effective = json.loads(request['validation_payload'])['task_context']
    barrier = core['evaluation_state']['barrier']
    assert barrier['active_obligation_count'] == 30 * 16 and 'active_obligation_ids' not in barrier
    assert len(barrier['open_round_ids']) <= 4 and barrier['open_round_ids_total'] == 30
    assert core['evaluation_state']['evaluator']['canaries_total'] >= 1
    assert 'canaries' not in core['evaluation_state']['evaluator']
    plan_domain = core['methods']['proton_pottsmpnn_redesign']['native_parameters']['center_plan_id']
    assert len(plan_domain['enum']) <= 4 and plan_domain['enum_total'] == 40
    assert core['presentation']['static_context_refs']['capability_notes']
    assert core['presentation']['context_indexes']['proton_plans']
    beam = core['methods']['complexa_beam']
    assert 'omitted_parameter_defaults' not in beam
    assert effective['methods']['complexa_beam']['omitted_parameter_defaults']['beam_width'] == 4
    assert beam['shared_native_parameters'] == 'complexa'
    shared = core['shared_native_parameters']['complexa']
    from trex.method_view import method_entries
    full = method_entries(context)['complexa_beam']['native_parameters']
    # The structural core view drops parameter descriptions (kept in the snapshot); the domains are lossless.
    plain = {name: {k: v for k, v in domain.items() if k != 'description'} if isinstance(domain, dict) else domain
             for name, domain in full.items()}
    assert {**shared, **beam['native_parameters']} == plain
    assert core['parent_supply']['ph_p1_qualification']['limitations_total'] == 4

def test_last_resort_reduction_keeps_the_action_contract(modern):
    (context, bodies) = _bodies(SMALL)
    body = copy.deepcopy(bodies['supervisor'])
    body['task_context']['oversized_unknown_member'] = {'blob': 'b' * 250000}
    system = campaign_contract.system_prompt('supervisor')
    (payload, receipt) = pack(body, system)
    sent = json.loads(payload)
    assert receipt['transmitted_receipt']['last_step'] == 'core_emergency'
    assert receipt['unclassified_paths'] == ['task_context.oversized_unknown_member']
    tc = sent['task_context']
    assert tc['oversized_unknown_member']['omitted_by_packing'] and tc['oversized_unknown_member']['sha256']
    assert tc['snapshot_id'] == context['snapshot_id'] and tc['summary_ref'] == context['summary_ref']
    assert tc['action_schema']['action_enum'] == context['action_schema']['action_enum']
    assert {c['candidate_id'] for c in sent['candidates']} == {c['candidate_id'] for c in body['candidates']}
    executable = [f for (f, c) in context['capabilities'].items() if c['executable']]
    assert all((tc['methods'][f]['executable'] for f in executable))

def test_mandatory_overflow_is_the_typed_context_ceiling(modern):
    context = growth.build_context(**SMALL)
    evidence = growth.evidence(context)
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    executable = next((f for (f, c) in context['capabilities'].items() if c['executable']))
    body['task_context']['methods'][executable]['native_parameters']['opaque'] = {'enum': ['e' * 280000]}
    factory = MagicMock()
    with pytest.raises(ContextRequestError, match='context_ceiling') as caught:
        chat(evidence=evidence, user_payload=json.dumps(body), system_prompt=campaign_contract.system_prompt('planner'), cfg=planner.PlannerCallConfig(), create_client=factory, parse_json=planner._extract_json)
    factory.assert_not_called()
    assert caught.value.usage['failure_kind'] == 'context_ceiling'
    assert classify_call(valid=False, abstain=False, fail_reason=f'call_error:ContextRequestError:{caught.value}', usage=caught.value.usage) == 'context_ceiling'

RECEIPT = {'schema': 'trex.ph-scope-qualification.v1', 'status': 'provisionally_qualified_for_bounded_pilot', 'receipt_id': '4d1e8cac', 'summary': {'positive_controls': 4, 'positive_controls_PH_P1_numeric_pass': 1}, 'limitations': list(growth.PH_P1_QUALIFICATION['limitations']), 'not_evidence_of': ['calibration', 'pH behaviour'], 'controls': [{'name': 'x'}]}


def test_target_frame_specification_is_unchanged(monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    state = {'ph_p1_qualification': {'status': RECEIPT['status']}, 'lane_executable': True}
    assert campaign_contract.specification(ph_state=state) == campaign_contract.specification()

def test_receipt_limitations_reach_the_admission_view_and_core(modern):
    view = runtime.ph_p1_qualification_view(None, None, {'admission_receipt': {'qualification': RECEIPT}})
    assert view['status'] == RECEIPT['status'] and view['limitations'] == RECEIPT['limitations']
    assert view['positive_controls_PH_P1_numeric_pass'] == 1 and 'controls' not in view
    context = growth.build_context(**SMALL)
    context['parent_supply']['ph_p1_qualification'] = view
    shown = prompt_view(context)
    assert shown['parent_supply']['ph_p1_qualification']['limitations'] == RECEIPT['limitations']
    core = core_view(shown, supervisor=False)['parent_supply']['ph_p1_qualification']
    assert core['status'] == RECEIPT['status'] and core['limitations_total'] == 4 and (len(core['limitations']) == 2)
    missing = runtime.ph_p1_qualification_view(None, None, {'admission_receipt': {'qualification': {'status': 'missing', 'reason': 'no_PH_P1_scope_qualification_receipt'}}})
    assert missing['status'] == 'missing' and missing['reason'] and (missing['limitations'] == [])

def test_packed_core_plan_keeps_parent_and_a_proton_card_builds(modern):
    context = growth.build_context(**SMALL)
    l_rows = [r for r in context['input_rows'] if r['family'] == 'structure_refilter']
    for (plan, row) in zip(context['proton_plans'], l_rows):
        plan['parent_ref'] = row['ref']
        plan['proton_execution']['parent_ref'] = row['ref']
    proton = context['capabilities']['proton_pottsmpnn_redesign']
    proton.update(executable=True, requires_parent_pdb=True)
    proton['native_parameters']['center_plan_id'] = {'enum': [p['center_plan_id'] for p in context['proton_plans']]}
    context.pop('context_sha256')
    context['context_sha256'] = digest(context)
    evidence = growth.evidence(context)
    system = campaign_contract.system_prompt('planner')
    body = json.loads(planner.build_user_prompt(evidence, [], []))
    # Forcing budget: the rest keeps the same 101,696 B room it had next to the former 98,304 B block.
    (payload, _) = pack(_max_dependency_evidence(body, system), system, max_bytes=MAX_REQUEST_BYTES - 32768)
    core = json.loads(payload)['task_context']
    assert core['presentation']['form'] == 'packed_core'
    plan = core['proton_plans']['items'][0]
    assert plan['parent_ref'] in [p['parent_ref'] for p in context['proton_plans']]
    assert core['proton_plans']['index_ref'] == context['context_indexes']['proton_plans']
    card = {'intent': 'mechanism_test', 'evidence_refs': [json.dumps([plan['parent_ref']['archive_id'], 'result', plan['parent_ref']['local_id']])], 'comparison_refs': [{'ref': plan['parent_ref']}], 'requested_observations': [{'request_id': 'L1', 'kind': 'af2_refold', 'protocol_id': 'canonical_af2_binder_aligned', 'input_role': 'generated_descendants'}], 'description': 'Pin the plan center to its neutral token', 'proposals': [{'method_family': family, 'config_delta': {'proton_pottsmpnn_redesign': {'center_plan_id': plan['center_plan_id'], 'num_designs': 2}}.get(family, {}), 'execution_parent_ref': plan['parent_ref']} for family in ['proton_pottsmpnn_redesign']]}
    hypotheses = planner._materialize_cards({'cards': [card]}, target_id='TRIMER_SITE_LOWER', tick_id=1)
    (built, rejections) = campaign_contract.build_with_rejections(hypotheses, evidence)
    assert not [r for r in rejections if r.code == 'paired_contract'], [(r.code, str(r)) for r in rejections]
    assert [c.method_family for c in built] == ['proton_pottsmpnn_redesign']
    assert built[0].intent_contract['proton_execution']['parent_ref'] == plan['parent_ref']

def test_index_row_lists_every_available_plan_with_its_parent():
    plans = [{'center_plan_id': f'p{i}', 'parent_ref': {'local_id': f'r{i}'}, 'origin_parent_key': f'k{i}', 'family': 'H', 'stage': 'A', 'reservation_status': 'available', 'proton_execution': {'x': i}} for i in range(3)]
    indexes = runtime.context_index_entries(growth.ARCHIVE, [], {}, [], [], [], plans=plans)
    (ref, row) = indexes['proton_plans']
    assert ref.local_id == 'index:proton_plans' and row['total'] == 3
    assert [i['parent_ref'] for i in row['items']] == [p['parent_ref'] for p in plans]
    assert all(('proton_execution' not in i for i in row['items']))
    assert 'proton_plans' not in runtime.context_index_entries(growth.ARCHIVE, [], {}, [], [], [])

@pytest.mark.parametrize('profile', ['target_frame_campaign', 'structural_campaign'])
def test_planner_prompt_states_initial_defaults(monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    text = campaign_contract.system_prompt('planner')
    assert 'an empty config uses native defaults' not in text
    assert '"num_seq_per_target":8' in text and '"num_seq_per_target":2' not in text
    assert 'omitted_parameter_defaults' in text and "campaign's sole allowed value" in text
    assert 'default falls outside them, choose one explicitly' in text

def _ledger(sequence_length=73):
    source = {'archive_id': 'a', 'kind': 'result', 'local_id': 'native', 'row_sha256': '0' * 64}
    receipt = {'archive_id': 'a', 'kind': 'result', 'local_id': 'L', 'row_sha256': '1' * 64}
    frozen = {'identity': {'chain_sequences': {'A': 'M' * 152, 'D': 'G' * sequence_length}}, 'chain_map': {'binder_chain': 'D', 'target_chains': ['A']}}
    return (source, receipt, {'batches': {'b': {'final_rows': [{'source_ref': source, 'frozen_input': frozen}]}}, 'obligations': {'o': {'source_ref': source, 'receipt_ref': receipt}}})

def test_binder_length_of_native_and_canonical_rows_and_blinded_withheld():
    from trex.proton import blinding
    (source, receipt, state) = _ledger()
    lengths = runtime.row_binder_lengths(state)
    assert lengths == {digest(source): 73, digest(receipt): 73}
    redacted = blinding.redacted_state(state, {'obligations': {'o'}, 'observations': set(), 'active': True})
    assert runtime.row_binder_lengths(redacted) == {digest(source): 73}

def test_length_bin_is_shown_for_modern_only(monkeypatch, modern):
    context = growth.build_context(**SMALL)
    view = prompt_view(context)
    assert all((isinstance(r['bins'].get('binder_length'), int) for r in view['input_rows']))
    from trex.decision_context import row_stub
    assert row_stub(view['input_rows'][0])['binder_length'] == view['input_rows'][0]['bins']['binder_length']
    target_frame = copy.deepcopy(context)
    target_frame['profile'] = 'target_frame_campaign'
    assert all(('binder_length' not in r['bins'] for r in prompt_view(target_frame)['input_rows']))

def test_utilization_view_and_barrier_sentence(modern, tmp_path, monkeypatch):
    from types import SimpleNamespace
    adapter = SimpleNamespace(archive=SimpleNamespace(root=tmp_path))
    assert runtime.utilization_view(adapter)['status'] == 'unobserved'
    (tmp_path / 'scheduler_observations.json').write_text(json.dumps({'allocated_observed_gpu_h': 100.0, 'idle_by_cause_gpu_h': {'committed_tranche_barrier': 25.0, 'awaiting_llm': 5.0, 'not_a_cause': 9.0}}))
    view = runtime.utilization_view(adapter)
    assert view['status'] == 'measured' and view['busy_fraction'] == pytest.approx(0.7)
    assert view['idle_gpu_h_by_cause'] == {'committed_tranche_barrier': 25.0, 'awaiting_llm': 5.0}
    assert 'longest lease' not in campaign_contract.system_prompt('planner')
    assert 'longest-running' not in view['scope'] and 'never holds planning' in view['scope']
    context = growth.build_context(**SMALL)
    assert core_view(prompt_view(context), supervisor=False)['utilization'] == context['utilization']
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    assert 'Planning starts when a worker is free' not in campaign_contract.system_prompt('planner')


# REWRITE alternatives of (4)-63/64/65: a dependency re-decision as the dialogue's second call.
@pytest.mark.parametrize('status, message', [('unknown', 'Provider identity is unverified'),
                                             ('unreported', 'Dependency request provider identity is unverified')])
def test_an_unverified_identity_ends_the_call_before_a_redecision(campaign, monkeypatch, status, message):
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    def second(clock, evidence, blocked):
        raise AssertionError('no re-decision after an unverified answer')
    out, client, _ = plan_with_redecision(campaign, monkeypatch, second, first_status=status)
    assert not out.valid and message in out.fail_reason, out.fail_reason
    assert client.chat.call_count == 1


def test_a_slow_redecision_is_clipped_to_the_role_time(campaign, monkeypatch):
    """The re-decision gets only the role time the first answer left, never a fresh call budget."""
    from trex.tests.fixtures.redecision_dialogue import final, plan_with_redecision
    from trex.tests.fixtures.role_dialogue import reply as role_reply
    def second(clock, evidence, blocked):
        clock['now'] += 40.0  # uses the rest of the role time
        return role_reply(final(blocked))
    out, client, created = plan_with_redecision(campaign, monkeypatch, second, first_s=160.0, timeout_s=100.0)
    assert client.chat.call_count == 2 == dialogue.DIALOGUE_CALLS
    assert [kw['timeout'] for kw in created] == [100.0, 40.0]
    assert out.usage['dialogue_budget']['dialogue_s'] == dialogue.DIALOGUE_CALLS * 100.0
    assert out.valid and len(out.cards) == 1, out.fail_reason


def test_a_slow_answer_and_its_redecision_each_get_their_own_call_budget(campaign, monkeypatch):
    from trex import planner as planner_module
    from trex.tests.fixtures.redecision_dialogue import final, plan_with_redecision
    from trex.tests.fixtures.role_dialogue import reply as role_reply
    def second(clock, evidence, blocked):
        clock['now'] += 120.0
        return role_reply(final(blocked))
    out, client, created = plan_with_redecision(campaign, monkeypatch, second, first_s=120.0, timeout_s=300.0)
    assert out.valid and len(out.cards) == 1, out.fail_reason
    assert client.chat.call_count == 2
    assert [kw['timeout'] for kw in created] == [300.0, 300.0]
    assert out.usage['dialogue_budget']['dialogue_s'] == dialogue.DIALOGUE_CALLS * 300.0
    # The first call keeps the configured provider retries; the re-decision has none.
    assert [kw['max_retries'] for kw in created] == [planner_module.PlannerCallConfig().max_retries, 0]
    assert out.usage['context_calls'][0]['dependency_redecision_required']


def test_a_redecision_is_not_sent_past_the_lease_bound(campaign, monkeypatch):
    """The first call keeps its own budget; the re-decision never runs past the earliest running lease bound."""
    import time
    from trex.tests.fixtures.redecision_dialogue import plan_with_redecision
    monkeypatch.setattr(dialogue, '_lease_bound', lambda context: time.time() - 1.0)
    def second(clock, evidence, blocked):
        raise AssertionError('no re-decision past the lease bound')
    out, client, _ = plan_with_redecision(campaign, monkeypatch, second)
    assert client.chat.call_count == 1
    assert out.usage['dependency_deferrals']['reason'] == 'role_time_budget_exhausted'
