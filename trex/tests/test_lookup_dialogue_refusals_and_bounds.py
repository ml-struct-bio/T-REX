"""LLM context and prompt bounds: lookup refusals and budgets, a bounded core and prompt contents.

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
from trex.llm import lookup_dialogue as dialogue
from trex.llm.base import LLMResponse
from trex.llm.call_outcome import classify_call
from trex.llm.lookup_dialogue import ContextRequestError, chat
from trex.llm.context_packing import CORE_REQUEST_BYTES, LOOKUP_RESERVE_BYTES, MAX_REQUEST_BYTES, REFUSAL_KEY, REFUSAL_MAX_BYTES, encode, lookup_cost, pack, pack_request, request_bytes
from trex.llm.context_limits import context_limits as _structural_limits
STRUCTURAL_MAX_REQUEST_BYTES = _structural_limits("structural_campaign")["max_request_bytes"]
from trex.tests.fixtures import prompt_growth as growth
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

def lookup(context, refs, key='needs_context_refs'):
    return {'snapshot_id': context['snapshot_id'], key: refs, 'rationale': 'need exact evidence'}

def row_ref(name, row):
    return {'archive_id': growth.ARCHIVE, 'kind': 'result', 'local_id': name, 'row_sha256': digest(row)}

def rehash(context):
    context.pop('context_sha256', None)
    context['context_sha256'] = digest(context)
    return context

def planner_chat(context, client, resolver, *, cfg=None):
    evidence = growth.evidence(context)
    return chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, growth.active_cards(4), []), system_prompt=campaign_contract.system_prompt('planner'), cfg=cfg or planner.PlannerCallConfig(), create_client=lambda *a, **k: client, parse_json=planner._extract_json, resolver=resolver)

def sent_body(client, index):
    return json.loads(client.chat.call_args_list[index].args[0][0]['content'])

def summary_too_large(refs):
    big = {'axis_stats': 'x' * 40000, "execution_realization": {"by_family": 'y' * 37000}, 'tick_id': 'tick-x'}
    raise runtime.ContextTooLarge(77169, LIMITS['max_expanded_bytes'], [{'ref': refs[0], 'row': big}])

def test_oversize_summary_ref_is_refused_and_the_planner_still_decides(modern):
    context = growth.build_context(**SMALL)
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [context['summary_ref']])), reply(FINAL)]
    (response, payload) = planner_chat(context, client, summary_too_large)
    assert client.chat.call_count == 2 and json.loads(response.text) == FINAL
    [refusal] = sent_body(client, 1)[REFUSAL_KEY]
    assert refusal['reason_code'] == 'row_over_lookup_limit'
    assert refusal['bytes'] == 77169 and refusal['limit'] == LIMITS['max_expanded_bytes']
    assert refusal['oversized_rows'][0]['largest_fields'][0][0] == 'axis_stats'
    assert refusal['lookup_rounds_remaining'] == 1 and 'needs_context_pages' in refusal['hint']
    assert 'context_expansions' not in json.loads(payload)
    assert response.usage['context_lookup_refusals'] == [refusal]
    assert len(json.dumps(refusal)) <= REFUSAL_MAX_BYTES // 2

def test_four_rows_over_the_transmitted_reserve_are_refused(modern):
    context = growth.build_context(**SMALL)
    rows = {f'row{i}': {'log': '"' * 7000, 'i': i} for i in range(4)}
    refs = [row_ref(name, row) for (name, row) in rows.items()]
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, refs)), reply(FINAL)]
    resolver = lambda requested: [{'ref': r, 'row': rows[r['local_id']]} for r in requested]
    planner_chat(context, client, resolver)
    [refusal] = sent_body(client, 1)[REFUSAL_KEY]
    assert refusal['reason_code'] == 'lookup_reserve_exceeded'
    assert refusal['bytes'] > LOOKUP_RESERVE_BYTES == refusal['limit'] and refusal['refs_requested'] == 4
    assert 'context_expansions' not in sent_body(client, 1)

def test_refused_rounds_count_and_the_round_limit_is_a_typed_error(modern):
    context = growth.build_context(**SMALL)
    rows = {f'r{i}': {'value': i} for i in range(3)}
    resolver = lambda requested: [{'ref': r, 'row': rows[r['local_id']]} for r in requested]
    stale = {**lookup(context, [row_ref('r0', rows['r0'])]), 'snapshot_id': digest('other')}
    too_many = lookup(context, [row_ref('r0', rows['r0'])] * 5)
    client = MagicMock()
    client.chat.side_effect = [reply(stale), reply(too_many), reply(FINAL)]
    (response, _) = planner_chat(context, client, resolver)
    codes = [r['reason_code'] for r in sent_body(client, 2)[REFUSAL_KEY]]
    assert codes == ['stale_snapshot', 'ref_count'] and sent_body(client, 2)['context_lookup_rounds_remaining'] == 0
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [row_ref(n, rows[n])])) for n in ('r0', 'r1', 'r2')]
    with pytest.raises(ContextRequestError, match='context_lookup_budget_exhausted') as caught:
        planner_chat(context, client, resolver)
    assert client.chat.call_count == LIMITS['max_lookup_rounds'] + 1
    assert caught.value.usage['failure_kind'] == 'context_lookup_budget_exhausted'
    assert classify_call(valid=False, abstain=False, fail_reason=f'call_error:ContextRequestError:{caught.value}', usage=caught.value.usage) == 'schema_invalid'

def test_integrity_failures_still_end_the_call(modern):
    context = growth.build_context(**SMALL)
    row = {'value': 1}
    client = MagicMock()
    client.chat.return_value = reply(lookup(context, [row_ref('r', row)]), status='unknown')
    with pytest.raises(ContextRequestError, match='identity is unverified'):
        planner_chat(context, client, lambda refs: [{'ref': refs[0], 'row': row}])
    client = MagicMock()
    client.chat.return_value = reply(lookup(context, [row_ref('r', row)]))
    with pytest.raises(ContextRequestError, match='frozen hash'):
        planner_chat(context, client, lambda refs: [{'ref': refs[0], 'row': {'value': 2}}])
    assert client.chat.call_count == 1

def test_target_frame_profile_keeps_fail_the_call(monkeypatch, tmp_path):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    monkeypatch.setenv('TREX_LLM_AUDIT_DIR', str(tmp_path))
    context = growth.build_context(**SMALL)
    context['profile'] = 'target_frame_campaign'
    rehash(context)
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [context['summary_ref']])), reply(FINAL)]
    with pytest.raises(ContextRequestError, match='byte limit') as caught:
        planner_chat(context, client, summary_too_large)
    assert client.chat.call_count == 1 and 'failure_kind' not in caught.value.usage

def test_supervisor_control_review_still_yields_a_decision(modern, monkeypatch):
    context = growth.build_context(**SMALL)
    context['review_scope'] = 'existing_work_control_only'
    batch = next((b for (b, lease) in context['leases'].items() if lease['dispatch_state'] == 'running'))
    context['leases'][batch]['dispatch_state'] = 'claimed'
    evidence = growth.evidence(rehash(context))
    extend = {'request_id': 'x1', 'action': 'extend', 'snapshot_id': context['snapshot_id'], 'subject_ref': {'archive_id': growth.ARCHIVE, 'kind': 'batch', 'local_id': batch}, 'reason_refs': [context['summary_ref']], 'reason': 'native outputs still arriving', 'expected_information': 'finish the running launch', 'resource_increment': {'gpu_h': 2.0, 'lease_expires_at': 2000000000.0, 'next_review_after_s': 2.5}}
    final = {'abstain': False, 'confidence': 0.6, 'mode_mixture': {'exploit': 0, 'rescue': 0, 'explore': 1}, 'candidate_decisions': [], 'actions': [extend], 'rationale': 'extend the running lease'}
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [context['summary_ref']])), reply(final)]
    monkeypatch.setattr(supervisor, 'create_client', lambda *a, **k: client)
    out = supervisor.call_supervisor(evidence, [], [], context_resolver=summary_too_large)
    assert out.valid, out.fail_reason
    assert [a['action'] for a in out.actions] == ['extend'] and client.chat.call_count == 2
    assert out.usage['context_lookup_refusals'][0]['reason_code'] == 'row_over_lookup_limit'

def test_resolver_reports_sizes_and_largest_fields():
    row = {'small': 1, 'big': 'z' * 5000, 'medium': list(range(300))}
    entries = [{'ref': {'local_id': 'r'}, 'row': row}]
    exc = runtime.ContextTooLarge(9000, 4096, entries)
    assert 'byte limit' in str(exc) and exc.size == 9000 and (exc.limit == 4096)
    assert [name for (name, _) in exc.detail[0]['largest_fields']] == ['big', 'medium', 'small']

class Clock:

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

def test_two_slow_lookups_succeed_with_per_call_budgets(modern, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(dialogue.time, 'monotonic', clock)
    context = growth.build_context(**SMALL)
    rows = {f'r{i}': {'value': i} for i in range(2)}
    responses = iter([reply(lookup(context, [row_ref('r0', rows['r0'])])), reply(lookup(context, [row_ref('r1', rows['r1'])])), reply(FINAL)])
    timeouts = []

    class Client:

        def chat(self, messages, **kwargs):
            if self.timeout < 120:
                raise TimeoutError('timed out')
            clock.now += 120.0
            return next(responses)

    def factory(*args, timeout, **kwargs):
        timeouts.append(timeout)
        client = Client()
        client.timeout = timeout
        return client
    evidence = growth.evidence(context)
    (response, payload) = chat(evidence=evidence, user_payload=planner.build_user_prompt(evidence, [], []), system_prompt=campaign_contract.system_prompt('planner'), cfg=planner.PlannerCallConfig(timeout_s=300), create_client=factory, parse_json=planner._extract_json, resolver=lambda refs: [{'ref': r, 'row': rows[r['local_id']]} for r in refs])
    assert json.loads(response.text) == FINAL and timeouts == [300, 300, 300]
    assert len(json.loads(payload)['context_expansions']) == 2
    assert response.usage['dialogue_budget']['dialogue_s'] == dialogue.DIALOGUE_CALLS * 300

def test_runaway_dialogue_is_bounded_and_typed(modern, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(dialogue.time, 'monotonic', clock)
    context = growth.build_context(**SMALL)
    rows = {f'r{i}': {'value': i} for i in range(3)}
    calls = []

    def slow(messages, **kwargs):
        clock.now += 460.0
        calls.append(1)
        name = f'r{len(calls) - 1}'
        return reply(lookup(context, [row_ref(name, rows[name])]))
    client = MagicMock()
    client.chat.side_effect = slow
    with pytest.raises(ContextRequestError, match='time budget') as caught:
        planner_chat(context, client, lambda refs: [{'ref': r, 'row': rows[r['local_id']]} for r in refs], cfg=planner.PlannerCallConfig(timeout_s=300))
    assert client.chat.call_count == 2
    assert caught.value.usage['failure_kind'] == 'timeout'
    assert classify_call(valid=False, abstain=False, fail_reason=f'call_error:ContextRequestError:{caught.value}', usage=caught.value.usage) == 'timeout'

def test_control_review_lookups_stop_before_the_earliest_running_lease(modern):
    import time
    context = growth.build_context(**SMALL)
    context['review_scope'] = 'existing_work_control_only'
    batch = next(iter(context['leases']))
    context['leases'][batch].update(dispatch_state='claimed', lease_expires_at=time.time() + 400, stop_requested=False)
    rehash(context)
    client = MagicMock()
    client.chat.return_value = reply(FINAL)
    (response, _) = planner_chat(context, client, None, cfg=planner.PlannerCallConfig(timeout_s=300))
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

def _max_lookup(body, system):
    trial = {**body, 'context_expansions': [{'ref': row_ref('big', {}), 'row': {'log': 'x' * 60000}}], 'context_lookup_rounds_remaining': 1}
    trial['context_expansions'][0]['row']['log'] += 'x' * (LOOKUP_RESERVE_BYTES - 8 - lookup_cost(trial, system))
    return trial

def _huge_notes(context):
    for cap in context['capabilities'].values():
        cap['runtime_evidence'] = {'summary': 's' * 3000, 'observations': [{'job_id': str(i), 'settings': 'q' * 300, 'worker_gpu_h': float(i), 'outcome': 'o' * 200} for i in range(8)]}
        cap['limitations'] = ['L' * 600 for _ in range(12)]

@pytest.mark.slow
@pytest.mark.parametrize('mutate', [None, _huge_notes], ids=['realistic_notes', '4kB_notes_12_limitations'])
def test_production_core_is_bounded_independent_of_receipt_notes(modern, mutate):
    STRUCTURAL_CORE_REQUEST_BYTES = _structural_limits("structural_campaign")["core_request_bytes"]
    (context, bodies) = _bodies(PRODUCTION, mutate=mutate)
    for (role, body) in bodies.items():
        system = campaign_contract.system_prompt(role)
        (_, core) = pack(body, system, max_bytes=STRUCTURAL_CORE_REQUEST_BYTES)
        assert core['request_bytes'] <= STRUCTURAL_CORE_REQUEST_BYTES
        assert core['transmitted_receipt']['last_step'] != 'core_emergency'
        (payload, receipt) = pack(_max_lookup(body, system), system)
        assert receipt['request_bytes'] <= STRUCTURAL_MAX_REQUEST_BYTES
        sent = json.loads(payload)['task_context']
        for cap in sent['methods'].values():
            assert len(encode(cap.get('receipt_notes') or {})) <= 400
        refused = {**_max_lookup(body, system), REFUSAL_KEY: [{'reason': 'r' * (REFUSAL_MAX_BYTES // 2 - 40)}]}
        assert pack(refused, system)[1]['request_bytes'] <= STRUCTURAL_MAX_REQUEST_BYTES

@pytest.mark.slow
def test_core_caps_growing_lists_and_keeps_full_values_reachable(modern):
    (context, bodies) = _bodies(PRODUCTION)
    system = campaign_contract.system_prompt('planner')
    request = pack_request(_max_lookup(bodies['planner'], system), system, max_bytes=MAX_REQUEST_BYTES)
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
    # The structural core view drops parameter descriptions (reachable by lookup); the domains are lossless.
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

def test_lookup_that_cannot_fit_next_to_the_core_is_refused(modern):

    def heavy(context):
        executable = next((f for (f, c) in context['capabilities'].items() if c['executable']))
        context['capabilities'][executable]['native_parameters']['opaque'] = {'enum': ['e' * (STRUCTURAL_MAX_REQUEST_BYTES - 95000)]}
    context = growth.build_context(**SMALL)
    heavy(context)
    rehash(context)
    row = {'log': 'x' * 50000}
    client = MagicMock()
    client.chat.side_effect = [reply(lookup(context, [row_ref('big', row)])), reply(FINAL)]
    planner_chat(context, client, lambda refs: [{'ref': refs[0], 'row': row}])
    [refusal] = sent_body(client, 1)[REFUSAL_KEY]
    assert refusal['reason_code'] == 'context_ceiling'
    assert 'context_expansions' not in sent_body(client, 1)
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
    (payload, _) = pack(_max_lookup(body, system), system, max_bytes=MAX_REQUEST_BYTES)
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
