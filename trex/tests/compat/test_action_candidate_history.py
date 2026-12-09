"""ActionCandidates without retired fields: execution, provenance and outbox replay.

CPU-only representation and execution-boundary fixtures; no native predictor or provider call
is exercised.
"""
import json
import time
from copy import deepcopy
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from trex import campaign_contract, controller, supervisor
from trex.analysis import decision_trace
from trex.archive import Archive
from trex.campaign.runtime import WorkerSlot
from trex.candidate_execution import runtime_bucket_for
from trex.candidate_hypotheses import (candidate_evidence_refs, candidate_purpose, candidate_source_hypotheses,
                                       complete_hypothesis_sources, hypothesis_ref, hypothesis_revision_index,
                                       load_observation_input_refs)
from trex.controller import _dispatch_record_metadata
from trex.dispatch_outcomes import dispatch_mode, unambiguous_launch_index
from trex.execution.control_actions import apply_actions
from trex.execution.result_processing import (OutputParserRegistry, WorkerOutputRequest,
                                              create_synthetic_result_record, process_worker_output)
from trex.identity import RecordRef
from trex.llm.context_packing import _candidates, _core_candidates, _core_hypotheses, _hypotheses, pack_request
from trex.methods.resolve import RESOLVED_METHODS_FILE, RESOLVED_SCHEMA
from trex.refilter_roles import CANONICAL_SCORE_CONVERSION
from trex.schemas import (ActionCandidate, DispatchRecord, HypothesisCard, LaunchDecision, PlannerOutput,
                          ResultRecord, TargetConstraint, to_jsonable)
from trex.supervisor import build_user_prompt
from trex.tests.fixtures.candidate_replay import _admit_fixture_parent, queue_twice
from trex.tests.fixtures.candidate_hypothesis_runtime import DESCRIPTION, compiled
from trex.tests.fixtures.campaign_control import action, bridge, campaign, launch  # noqa: F401 (fixtures)
from trex.tests.fixtures.supervisor_duplicate_priority import _dec
from trex.tests.fixtures.observations_request_lifecycle import obs  # noqa: F401 (fixture)
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401 (fixture)


def test_canonical_outbox_restart_reuses_recorded_candidate_without_retired_fields(bridge):
    (adapter, _) = _admit_fixture_parent(bridge)
    state = adapter.ledger._read_view()
    assert all((not state['batches'][o['batch_id']].get('approved_candidate') for o in state['obligations'].values() if o['status'] == 'queued'))
    (candidate,) = adapter.evaluation_candidates()
    assert type(candidate) is ActionCandidate
    for field in ('operator_id', 'downstream_route_plan', 'estimated_cost_class', 'evidence_refs'):
        assert not hasattr(candidate, field), field
    queue_twice(adapter, candidate)


def test_canary_outbox_restart_reuses_recorded_candidate_without_retired_fields(bridge):
    from trex.tests.fixtures.tranches_ledger_liveness import canary_input, degraded_without_L
    (adapter, _, pdb) = bridge
    degraded_without_L(bridge)
    adapter.qualification_canary_input = canary_input(adapter, pdb)
    assert adapter.service_evaluator_canary()['status'] == 'queued'
    (candidate,) = adapter.canary_candidates()
    assert type(candidate) is ActionCandidate
    for field in ('operator_id', 'lane_id', 'estimated_cost_class'):
        assert not hasattr(candidate, field), field
    queue_twice(adapter, candidate)


@pytest.mark.parametrize('removed,label', [('downstream_route_plan', 'route-restart'), ('expected_signal', 'signal-restart')],
                         ids=['downstream_route_plan', 'expected_signal'])
def test_advisory_restart_reuses_recorded_candidate_without_retired_field(obs, removed, label):
    from trex.tests.fixtures.observation_hypothesis_refs import _admit, _card, _queued, reproject
    (adapter, evidence) = obs
    card = _card(label)
    adapter.archive.append(card)
    oid = _admit(adapter, reproject(adapter, evidence), card.hypothesis_id)
    candidate = _queued(adapter, oid)
    assert not hasattr(candidate, removed)
    queue_twice(adapter, candidate)


# (field, replacement); a dict replacement is merged into the candidate's config_delta.
EXECUTION_CONFLICTS = [
    ('config_delta', {'request_key': 'changed'}),
    ('config_delta', {'attempt': 99}),
    ('method_family', 'other-family'),
    ('parent_result_id', 'different-parent'),
    ('refilter_role', 'parent_model_refold'),
]


@pytest.mark.parametrize('field,change', EXECUTION_CONFLICTS,
                         ids=['config_delta-request_key', 'config_delta-attempt', 'method_family',
                              'parent_result_id-different', 'refilter_role'])
def test_outbox_restart_rejects_execution_conflict(bridge, field, change):
    (adapter, _) = _admit_fixture_parent(bridge)
    (candidate,) = adapter.evaluation_candidates()
    value = {**candidate.config_delta, **change} if field == 'config_delta' else change
    adapter.archive.append(replace(candidate, **{field: value}))
    with pytest.raises(ValueError, match='Materialized evaluation candidate changed'):
        adapter.queue_evaluations([])

# --- cost ----------------------------------------------------------------------

def compact(body, form):
    if form == 'compact':
        _candidates(body)
    elif form == 'core':
        _candidates(body)
        _core_candidates(body)
    return body

@pytest.mark.parametrize('form', ['full', 'compact', 'core', 'packed'])
def test_current_compiler_and_role_views_have_no_cost_copy(campaign, form):
    (_, evidence, card, candidate) = compiled(campaign)
    assert len(fields(candidate)) == 7 and (not hasattr(candidate, 'estimated_cost_class'))
    assert 'estimated_cost_class' not in candidate.intent_contract
    body = json.loads(supervisor.build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        body = json.loads(pack_request(body, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    else:
        compact(body, form)
    row = body['candidates'][0]
    assert 'estimated_cost_class' not in row
    assert row['config_delta'] == {'num_sequences': 2} and row['parent_result_id'] == 'r'

def test_actual_numeric_lease_admission_does_not_need_cost_class(campaign):
    (adapter, evidence, _, candidate) = compiled(campaign)
    approved = action(evidence, candidate, budget=0.1)
    before = deepcopy(approved)
    result = apply_actions(adapter, evidence.task_context, [approved], [candidate], decision_id='cost-free-authority', selected_launches=[launch(candidate)])
    assert result.responses
    batch = adapter.ledger.read()['batches'][candidate.candidate_id]
    assert batch['cap_gpu_h'] == 0.1 and batch['charged_gpu_h'] == 0.0
    assert batch['lease_expires_at'] == approved['resource_increment']['lease_expires_at']
    assert batch['next_review_after_s'] == approved['resource_increment']['next_review_after_s']
    assert 'estimated_cost_class' not in batch['approved_candidate']
    assert approved == before

def test_current_advisory_restart_keeps_exact_source_without_new_cost_or_duplicate_launch(obs):
    from trex.candidate_hypotheses import hypothesis_ref
    from trex.observations import dispatch
    from trex.tests.fixtures.observation_hypothesis_refs import _card
    from trex.tests.fixtures.observations_request_lifecycle import admit, item, ref_of, reproject
    adapter, evidence = obs
    source = _card('restored-advisory-restart')
    adapter.archive.append(source)
    evidence = reproject(adapter, evidence)
    exact = hypothesis_ref(source, archive_id=adapter.origin)
    admitted = admit(adapter, evidence,
        [item(ref_of(evidence), hypothesis_id=source.hypothesis_id)],
        'restored-source-request', 'restored-source-decision')
    oid = admitted['observation_requests'][0]['observation_id']
    candidate = next(c for c in dispatch.candidates(adapter.ledger.read())
                     if c.config_delta['observation_id'] == oid)
    assert candidate.hypothesis_refs == [exact]
    adapter.archive.append(replace(source, description='A later source revision must not be substituted'))
    ledger_before = adapter.ledger.read()
    queue_twice(adapter, candidate)
    assert adapter.ledger.read() == ledger_before
    restored = [c for c in adapter.archive.iter_records(ActionCandidate)
                if c.candidate_id == candidate.candidate_id]
    assert len(restored) == 1 and restored[0].hypothesis_refs == [exact]
    assert restored[0].config_delta == candidate.config_delta

# --- evidence ------------------------------------------------------------------

def test_source_evidence_merges_exact_revisions_in_recorded_order(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    first = replace(card, evidence_refs=['A', 'shared'])
    second = replace(card, evidence_refs=['shared', 'B'])
    candidate = replace(candidate, hypothesis_refs=[hypothesis_ref(first, archive_id=adapter.origin), hypothesis_ref(second, archive_id=adapter.origin)])
    assert candidate_evidence_refs(candidate, hypothesis_revision_index([second, first]), archive_id=adapter.origin) == ['A', 'shared', 'B']
    assert not hasattr(candidate, 'evidence_refs')

def test_new_unresolved_source_cannot_borrow_parent_as_original_scientific_evidence(campaign):
    (adapter, _, _, candidate) = compiled(campaign)
    assert candidate.parent_result_id
    assert candidate_evidence_refs(candidate, {}, archive_id=adapter.origin) == []

def test_task_request_uses_original_evidence_without_numeric_request_changes(campaign):
    from trex.tasks.runtime import request_for
    (adapter, _, card, candidate) = compiled(campaign)
    card = replace(card, evidence_refs=['evidence', 'observed-failure'])
    candidate = replace(candidate, parent_result_id=None, method_family='rfd4_proteina', hypothesis_refs=[hypothesis_ref(card, archive_id=adapter.origin)])
    control = SimpleNamespace(action_caps_s={'rfd4_proteina': 30}, queue_seconds=2, bundle=SimpleNamespace(primary_state='human', sha256='b' * 64))
    args = (control, SimpleNamespace(snapshot_id='a' * 64), [])
    kwargs = dict(hypothesis_index=hypothesis_revision_index([card]), archive_id=adapter.origin)
    new_request = request_for(candidate, *args, **kwargs)
    old_request = request_for(candidate, *args, **kwargs)
    assert new_request == old_request
    assert new_request.evidence_refs == tuple(card.evidence_refs)
    assert new_request.cost_gpu_hours == 90 / 3600 and new_request.wall_seconds_bound == 90

def test_advisory_dispatch_reuses_admitted_input_and_preserves_old_list_on_restart(obs):
    from trex.tests.fixtures.observation_hypothesis_refs import _admit, _card, _queued, reproject
    (adapter, evidence) = obs
    card = _card('evidence-restart')
    adapter.archive.append(card)
    oid = _admit(adapter, reproject(adapter, evidence), card.hypothesis_id)
    candidate = _queued(adapter, oid)
    assert not hasattr(candidate, 'evidence_refs')
    inputs = load_observation_input_refs(adapter.archive, [candidate])
    assert inputs[oid] == RecordRef.from_json(adapter.ledger.read()['advisory_observations'][oid]['input_ref'])
    queue_twice(adapter, candidate)

def test_observation_inputs_use_one_existing_ledger_read_for_many_candidates(tmp_path, monkeypatch):
    from trex.execution import tranches
    from trex.observations.dispatch import candidates
    origin = '11111111-1111-4111-8111-111111111111'
    source = RecordRef(origin, 'result', 'parent', 'a' * 64)
    input_ref = RecordRef(origin, 'receipt', 'actual-input', 'b' * 64)
    state = {'archive_id': origin, 'advisory_observations': {}}
    for oid in ('o1', 'o2'):
        state['advisory_observations'][oid] = dict(observation_id=oid, status='queued', execution_family='protenix_v2', attempts=[], requests=[], frozen_input={'source_ref': source.to_dict()}, input_ref=input_ref.to_dict(), kind='target_panel', protocol_id='panel-v1', protocol_spec_sha256='c' * 64)
    pool = candidates(state)
    (tmp_path / 'sequence_tranches.json').write_text('{}')
    calls = []

    class ExistingLedger:

        def __init__(self, root):
            assert root == tmp_path

        def _read_view(self):
            calls.append('read')
            return state
    monkeypatch.setattr(tranches, 'TrancheLedger', ExistingLedger)
    inputs = load_observation_input_refs(SimpleNamespace(root=tmp_path), pool)
    assert calls == ['read'] and inputs == {'o1': input_ref, 'o2': input_ref}
    for candidate in pool:
        assert candidate_evidence_refs(candidate, observation_inputs=inputs) == [input_ref.key]
        assert source.key not in candidate_evidence_refs(candidate, observation_inputs=inputs)

def test_no_observation_candidates_never_open_ledger(campaign, monkeypatch):
    from trex.execution import tranches
    (adapter, _, _, candidate) = compiled(campaign)

    def forbidden(*args, **kwargs):
        raise AssertionError('Ordinary source evidence must not read the observation ledger')
    monkeypatch.setattr(tranches, 'TrancheLedger', forbidden)
    assert load_observation_input_refs(adapter.archive, [candidate]) == {}

@pytest.mark.parametrize('root_kind', ['path', 'string', 'archive'])
def test_observation_absent_ledger_stays_explicitly_unknown(campaign, tmp_path, root_kind):
    (_, _, _, candidate) = compiled(campaign)
    candidate = replace(candidate, hypothesis_refs=[], config_delta={'observation_id': 'missing'})
    root = tmp_path if root_kind == 'path' else str(tmp_path) if root_kind == 'string' else SimpleNamespace(root=tmp_path)
    assert load_observation_input_refs(root, [candidate]) == {'missing': None}
    assert candidate_evidence_refs(candidate, observation_inputs={'missing': None}) == []

def test_diagnosis_baseline_fallback_uses_same_original_evidence(campaign):
    from trex.diagnosis_outcome import compute_diagnosis_outcomes
    from trex.tests.fixtures.prototypes import _rec
    (adapter, _, card, candidate) = compiled(campaign)
    card = replace(card, evidence_refs=['p'])
    candidate = replace(candidate, parent_result_id=None, intent_contract={**candidate.intent_contract, 'primary_comparison_ref': None}, hypothesis_refs=[hypothesis_ref(card, archive_id=adapter.origin)])
    parent = _rec('p', [], pLDDT=70.0, iPAE=0.35, binder_scRMSD=2.0, complexa_native_ipTM=0.4)
    child = _rec('c', [candidate.candidate_id], pLDDT=94.0, iPAE=0.18, binder_scRMSD=1.0, complexa_native_ipTM=0.8)
    new = compute_diagnosis_outcomes([parent, child], spawning_actions={'c': candidate}, hypotheses=[card])
    old = compute_diagnosis_outcomes([parent, child], spawning_actions={'c': candidate}, hypotheses=[card])
    assert new == old and new

def test_report_keeps_exact_source_evidence_and_no_candidate_copy(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    newer = replace(card, evidence_refs=['later-unrelated-list'])
    adapter.archive.append(newer)
    adapter.archive.append(replace(evidence, tick_id='tick_2'))
    adapter.archive.append(candidate)
    adapter.archive.append(LaunchDecision('source-evidence-launch', 'tick_2', candidate.candidate_id, 'selected', None, 'fixture'))
    [trace] = decision_trace(adapter.archive.root)
    [source] = [row for row in trace['hypotheses'] if row.get('ref') == candidate.hypothesis_refs[0].to_dict()]
    assert source['evidence_refs'] == card.evidence_refs
    assert 'evidence_refs' not in trace['launches'][0]

def test_report_keeps_admitted_observation_input_distinct_from_parent(obs):
    from trex.tests.fixtures.observation_hypothesis_refs import _admit, _card, _queued, reproject
    (adapter, evidence) = obs
    card = _card('evidence-report')
    adapter.archive.append(card)
    oid = _admit(adapter, reproject(adapter, evidence), card.hypothesis_id)
    candidate = _queued(adapter, oid)
    adapter.archive.append(replace(evidence, tick_id='tick_2'))
    adapter.archive.append(candidate)
    adapter.archive.append(LaunchDecision('observation-evidence-launch', 'tick_2', candidate.candidate_id, 'selected', None, 'fixture'))
    [trace] = decision_trace(adapter.archive.root)
    admitted = adapter.ledger.read()['advisory_observations'][oid]['input_ref']
    assert trace['observation_inputs'][oid] == {'ref': admitted}
    assert trace['launches'][0]['parent_result_id'] == candidate.parent_result_id

def test_read_only_report_never_opens_a_ledger_write_lock(obs, monkeypatch):
    from trex.execution import tranches
    from trex.tests.fixtures.observation_hypothesis_refs import _admit, _card, _queued, reproject
    (adapter, evidence) = obs
    card = _card('readonly-observation-report')
    adapter.archive.append(card)
    oid = _admit(adapter, reproject(adapter, evidence), card.hypothesis_id)
    candidate = _queued(adapter, oid)
    admitted = adapter.ledger.read()['advisory_observations'][oid]['input_ref']
    adapter.archive.append(replace(evidence, tick_id='tick_2'))
    adapter.archive.append(candidate)
    adapter.archive.append(LaunchDecision('readonly-observation-launch', 'tick_2', candidate.candidate_id, 'selected', None, 'fixture'))
    before = {str(p.relative_to(adapter.archive.root)): p.stat().st_mtime_ns for p in adapter.archive.root.rglob('*') if p.is_file()}

    def forbidden(*args, **kwargs):
        raise AssertionError('A read-only report must not open a ledger lock for writing')
    monkeypatch.setattr(tranches, '_shared_lock', forbidden)
    [trace] = decision_trace(adapter.archive.root)
    assert trace['observation_inputs'][oid] == {'ref': admitted}
    after = {str(p.relative_to(adapter.archive.root)): p.stat().st_mtime_ns for p in adapter.archive.root.rglob('*') if p.is_file()}
    assert after == before

# --- feasibility ---------------------------------------------------------------

def _runtime_candidate(family='proteinmpnn_redesign', **changes):
    return replace(ActionCandidate('runtime-case', [], None, family, {}), **changes)

def save(path, value):
    path.write_text(json.dumps(value))

def frozen(root, family, bucket):
    save(root / RESOLVED_METHODS_FILE, {'schema': RESOLVED_SCHEMA, 'methods': {family: {'spec': {'capability': {'runtime_bucket_id': bucket}}}}})

@pytest.mark.parametrize('marker', ['tranche_obligation_id', 'evaluator_canary_id'])
@pytest.mark.parametrize('profile', ['canonical_af2_binder_aligned'])
def test_system_canonical_uses_frozen_profile_not_generic_method(tmp_path, marker, profile):
    candidate = _runtime_candidate('structure_refilter', config_delta={marker: 'existing-obligation'})
    frozen(tmp_path, 'structure_refilter', 'rb_generic_method')
    save(tmp_path / 'tranche_controller_config.json', {'observation_profile': profile})
    assert runtime_bucket_for(candidate, archive_root=tmp_path) == profile

def test_system_canonical_preserves_controller_existing_default_profile(tmp_path):
    candidate = _runtime_candidate('structure_refilter', config_delta={'evaluator_canary_id': 'canary'})
    save(tmp_path / 'tranche_controller_config.json', {})
    assert runtime_bucket_for(candidate, archive_root=tmp_path) == 'canonical_af2_target_aligned'

def test_optional_proton_uses_actual_frozen_extension_binding(tmp_path):
    candidate = _runtime_candidate('proton_potts')
    save(tmp_path / RESOLVED_METHODS_FILE, {'schema': RESOLVED_SCHEMA, 'methods': {candidate.method_family: {'origin': 'backend_extension', 'binding': {}, 'lane_level': 'P3'}}})
    save(tmp_path / 'run_provenance.json', {'backend_extensions': [{'family': candidate.method_family, 'runtime_bucket_id': 'proton_actual_pinned_cpu'}]})
    assert runtime_bucket_for(candidate, archive_root=tmp_path) == 'proton_actual_pinned_cpu'

def _write_launch(directory, candidate, bucket):
    save(directory / 'launch.json', {'candidate_id': candidate.candidate_id, 'family': candidate.method_family, 'method_definition': {'family': candidate.method_family, 'runtime_bucket_id': bucket}})

def test_standalone_native_parser_uses_actual_launch_definition(tmp_path):
    candidate = _runtime_candidate()
    _write_launch(tmp_path, candidate, 'rb_native_launch')
    assert runtime_bucket_for(candidate, output_directory=tmp_path) == 'rb_native_launch'

@pytest.mark.parametrize('damage', ['candidate', 'family', 'definition', 'placeholder'])
def test_foreign_or_placeholder_native_binding_is_not_used(tmp_path, damage):
    candidate = _runtime_candidate()
    _write_launch(tmp_path, candidate, 'rb_native_launch')
    path = tmp_path / 'launch.json'
    value = json.loads(path.read_text())
    if damage == 'candidate':
        value['candidate_id'] = 'someone-else'
    elif damage == 'family':
        value['family'] = 'other-method'
    elif damage == 'definition':
        value['method_definition']['family'] = 'other-method'
    else:
        value['method_definition']['runtime_bucket_id'] = 'defined_by_adapter_revision'
    save(path, value)
    with pytest.raises(ValueError):
        runtime_bucket_for(candidate, output_directory=tmp_path)

@pytest.mark.parametrize('return_code', [0, 1, -9])
def test_synthetic_completion_and_failure_keep_runtime_and_accounting(return_code):
    candidate = _runtime_candidate()
    kwargs = dict(parent_ids=[candidate.candidate_id], target_id='fixture', tick_id='tick', return_code=return_code, elapsed_gpu_hours=0.125, refilter_role='', refilter_source_family='', created_at_epoch_seconds=12345)
    new_result = create_synthetic_result_record(candidate=candidate,  **kwargs)
    assert not hasattr(new_result, 'runtime_bucket_id')
    assert new_result.gpu_h == 0.125

@pytest.mark.parametrize('marker', ['tranche_obligation_id', 'evaluator_canary_id'])
def test_missing_system_profile_does_not_fall_through_generic_method(tmp_path, marker):
    candidate = _runtime_candidate('structure_refilter', config_delta={marker: 'existing-obligation'})
    frozen(tmp_path, 'structure_refilter', 'rb_generic_method')
    with pytest.raises(ValueError, match='observation-profile'):
        runtime_bucket_for(candidate, archive_root=tmp_path)

@pytest.mark.parametrize('marker', ['tranche_obligation_id', 'evaluator_canary_id', 'observation_id'])
def test_generic_launch_cannot_replace_an_absent_system_source(tmp_path, marker):
    candidate = _runtime_candidate('structure_refilter', config_delta={marker: 'existing-obligation'})
    _write_launch(tmp_path, candidate, 'rb_generic_launch')
    with pytest.raises(ValueError, match='source runtime binding'):
        runtime_bucket_for(candidate, output_directory=tmp_path)
    assert runtime_bucket_for(candidate, binding='actual_system_source') == 'actual_system_source'

def test_current_parse_context_preserves_explicit_source_and_elapsed_charge(tmp_path, monkeypatch):
    candidate = _runtime_candidate()
    target = TargetConstraint(target_id='fixture', target_class='test')
    observed = []

    def parser(directory, context):
        observed.append((directory, context.runtime_bucket_id, context.parent_ids))
        return []
    monkeypatch.setattr('trex.execution.result_processing._parse_output_directory', lambda **kw: parser(kw['output_directory'], kw['parser_context']))
    registry = OutputParserRegistry()
    current_result = process_worker_output(WorkerOutputRequest(candidate, tmp_path, target, 'tick', elapsed_gpu_hours=0.75, previously_archived_gpu_hours=0.25, runtime_bucket_id='rb_actual_execution'), parser_registry=registry)
    assert current_result.elapsed_gpu_hours_delta == 0.5
    assert observed == [(tmp_path, 'rb_actual_execution', [candidate.candidate_id])]

# --- lane ----------------------------------------------------------------------

@pytest.mark.parametrize('form', ['full', 'packed', 'core'])
def test_compiler_and_prompt_do_not_store_or_offer_a_lane_choice(campaign, form):
    (_, evidence, card, candidate) = compiled(campaign)
    assert type(candidate) is ActionCandidate
    assert not hasattr(candidate, 'lane_id')
    assert 'lane_id' not in to_jsonable(candidate)
    assert 'lane_id' not in candidate.intent_contract
    assert candidate.parent_result_id == 'r' and candidate.config_delta == {'num_sequences': 2}
    assert evidence.task_context['capabilities'][candidate.method_family]['lane_id'] == 'redesign'
    body = json.loads(build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        body = json.loads(pack_request(body, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    elif form == 'core':
        _candidates(body)
        _core_candidates(body)
    assert 'lane_id' not in body['candidates'][0]
    assert 'lane_id' not in body['task_context']['methods'][candidate.method_family]
    assert body['candidates'][0]['config_delta'] == candidate.config_delta

def test_resource_dispatch_and_gpu_cost_do_not_depend_on_a_candidate_lane(campaign, tmp_path, monkeypatch):
    from trex.execution.dispatch import dispatch_pending_to_free_slots
    from trex.execution import tranche_controller
    from trex.execution.worker_accounting import inflight_gpu_h
    from trex.tests.fixtures.execution_dispatch import _dependencies
    (_, _, _, candidate) = compiled(campaign)
    cpu = replace(candidate, candidate_id='cpu', method_family='proton_pottsmpnn_redesign')
    gpu = replace(candidate, candidate_id='gpu', method_family='rfd4_proteina')
    cpu = cpu
    gpu = gpu
    monkeypatch.setattr(tranche_controller, 'active', lambda archive: SimpleNamespace(adaptive=False, ledger=SimpleNamespace(native_cpu_resources=lambda : {'cpu': {'native_resource': 'cpu', 'native_cpu_threads': 4}})))
    monkeypatch.setenv('TREX_NATIVE_CPU_THREADS', '4')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '4')
    pool = [WorkerSlot(0, '0'), WorkerSlot(1, 'cpu')]
    (queued, started) = (['cpu', 'gpu'], [])

    def dispatch(value, **kwargs):
        started.append((value.candidate_id, kwargs['gpu_id']))
        return (SimpleNamespace(pid=None, poll=lambda : None), tmp_path / value.candidate_id, '', '')
    assert dispatch_pending_to_free_slots(pool, queued, {'cpu': cpu, 'gpu': gpu}, archive=None, target=None, target_pdb=None, archive_root=tmp_path, round_id=0, dispatch_candidate=dispatch, dependencies=_dependencies()) == 2
    assert started == [('gpu', '0'), ('cpu', 'cpu')] and (not queued)
    now = time.time()
    cpu_only = WorkerSlot(1, 'cpu', cand=cpu, proc=SimpleNamespace(poll=lambda : None), launched_at=now - 3600)
    assert inflight_gpu_h([cpu_only], now) == 0

# --- operator ------------------------------------------------------------------

def test_compiler_does_not_store_or_require_an_operator_choice(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    raw = to_jsonable(candidate)
    assert type(candidate) is ActionCandidate
    assert not hasattr(candidate, 'operator_id')
    assert 'operator_id' not in raw
    assert 'operator_id' not in candidate.intent_contract
    assert candidate.config_delta == {'num_sequences': 2}
    assert candidate.parent_result_id == 'r'
    assert candidate.intent_contract['frozen_parent']
    assert [source.local_id for source in candidate.hypothesis_refs] == [card.hypothesis_id]
    capability = evidence.task_context['capabilities'][candidate.method_family]
    assert capability['operator_id'] == 'proteinmpnn_redesign_default'
    projected = campaign_contract.prompt_context(evidence)
    assert 'operator_id' not in projected['methods'][candidate.method_family]
    assert capability['operator_id'] == 'proteinmpnn_redesign_default'

@pytest.mark.parametrize('form', ['full', 'packed', 'core'])
def test_candidate_view_omits_only_the_absent_operator(campaign, form):
    (adapter, evidence, card, candidate) = compiled(campaign)
    payload = json.loads(build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        payload = json.loads(pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    elif form == 'core':
        _candidates(payload)
        _hypotheses(payload)
        _core_candidates(payload)
        _core_hypotheses(payload)
    row = payload['candidates'][0]
    assert row['config_delta'] == candidate.config_delta
    assert row['parent_result_id'] == candidate.parent_result_id
    assert payload['hypotheses'][0]['description'] == DESCRIPTION
    assert 'operator_id' not in row
    assert row['hypothesis_refs'] == [ref.to_dict() for ref in candidate.hypothesis_refs]

@pytest.mark.parametrize('collection', ['route_values'])
def test_campaign_bounded_evidence_preserves_recorded_operator_without_mutating_source(collection, monkeypatch):
    from trex.decision_context import evidence_view
    from trex.tests.fixtures.planner_parsing import _empty_evidence
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    rows = [{'family': 'rfd4_proteina', 'operator_id': None, 'config_delta': {'num_samples': 8}}, {'family': 'complexa_best_of_n', 'operator_id': 'historical-label', 'config_delta': {'num_samples': 4}}]
    evidence = replace(_empty_evidence(), **{collection: rows})
    shown = evidence_view(evidence)[collection]['items']
    assert shown[0]['operator_id'] is None  # bounded raw evidence preserves recorded null
    assert shown[1]['operator_id'] == 'historical-label'
    assert rows[0]['operator_id'] is None
    assert shown[0]['config_delta'] == rows[0]['config_delta']

def test_actual_late_alias_preserves_the_already_materialized_modern_candidate(bridge):
    from trex.observations import ledger as observation_ledger
    from trex.tests.fixtures.tranche_controller import add_final
    from trex.tests.fixtures.tranches_ledger_liveness import add_observation
    (adapter, generator, _) = bridge
    add_final(bridge)
    adapter.observe_generation(generator, cumulative_gpu_h=0.001, final=True)
    row = adapter.ledger.read()['batches']['g']['final_rows'][0]
    add_observation(adapter.ledger, 'g', row)
    pending = []
    first = adapter.queue_evaluations(pending)
    modern = next((c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id.startswith('tranche_obs_')))
    assert type(modern) is ActionCandidate
    archived_bytes = (adapter.archive.root / 'action_candidates.jsonl').read_bytes()
    late_source = HypothesisCard('unknown-late-alias', 1, 'Measure this already queued observation.', [], proposals=[])
    adapter.archive.append(late_source)
    exact_source = hypothesis_ref(late_source, archive_id=adapter.origin).to_dict()
    add_observation(adapter.ledger, 'g', row, hypothesis_id=late_source.hypothesis_id,
                    hypothesis_ref=exact_source)
    [rebuilt] = adapter.observation_candidates()
    assert type(rebuilt) is ActionCandidate
    assert adapter.queue_evaluations(pending) == first
    assert (adapter.archive.root / 'action_candidates.jsonl').read_bytes() == archived_bytes
    stored = [c for c in adapter.archive.iter_records(ActionCandidate) if c.candidate_id == modern.candidate_id]
    assert len(stored) == 1 and type(stored[0]) is ActionCandidate
    assert stored[0].hypothesis_refs == [] and (not hasattr(stored[0], 'operator_id'))
    requests = next(iter(observation_ledger.records(adapter.ledger.read()).values()))['requests']
    assert any(r.get('hypothesis_id') == late_source.hypothesis_id and r.get('hypothesis_ref') == exact_source for r in requests)

# --- route ---------------------------------------------------------------------

def current_fixture(candidate):
    """Construct a current test source, without upgrading any archive record."""
    values = {field.name: getattr(candidate, field.name) for field in fields(ActionCandidate) if field.name != 'hypothesis_refs'}
    return ActionCandidate(hypothesis_refs=list(getattr(candidate, 'hypothesis_refs', [])), **values)

@pytest.mark.parametrize('form', ['full', 'packed', 'core'])
def test_compiler_and_role_views_omit_only_the_removed_current_route(campaign, form):
    (_, evidence, card, candidate) = compiled(campaign)
    assert len(fields(candidate)) == 7 and (not hasattr(candidate, 'downstream_route_plan'))
    assert 'downstream_route_plan' not in candidate.intent_contract
    body = json.loads(build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        body = json.loads(pack_request(body, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    elif form == 'core':
        _candidates(body)
        _core_candidates(body)
    row = body['candidates'][0]
    assert row['config_delta'] == candidate.config_delta and row['parent_result_id'] == 'r'
    if form == 'full' and False:
        assert row['downstream_route_plan'] == ['structure_refilter']
    elif not False:
        assert 'downstream_route_plan' not in row

def test_actual_ledger_child_inherits_source_shape_without_using_its_route(bridge, monkeypatch):
    (adapter, generator) = _admit_fixture_parent(bridge)
    source = current_fixture(generator)
    state = deepcopy(adapter.ledger._read_view())
    for obligation in state['obligations'].values():
        if obligation['status'] == 'queued':
            state['batches'][obligation['batch_id']]['approved_candidate'] = to_jsonable(source)
    monkeypatch.setattr(adapter.ledger, '_read_view', lambda : state)
    children = adapter.evaluation_candidates()
    assert children and all((type(child) is type(source) for child in children))
    for child in children:
        assert child.method_family == 'structure_refilter' and child.refilter_role == CANONICAL_SCORE_CONVERSION
        if 'current' == 'current':
            assert not hasattr(child, 'downstream_route_plan')
        else:
            assert child.downstream_route_plan == []
    assert source.config_delta == generator.config_delta

def test_unbound_controller_parse_records_native_cost_without_retired_auto_chain(tmp_path, monkeypatch, fake_generator):
    from trex.tests.fixtures.controller_integration_failure_reproductions import slot_at, record
    monkeypatch.delenv('TREX_CAMPAIGN_GOAL_PROFILE', raising=False)
    monkeypatch.setenv('TREX_REQUIRE_ESMFOLD2', '0')
    archive = Archive(tmp_path / 'archive')
    slot = slot_at(tmp_path)
    runtime_bucket = runtime_bucket_for(slot.cand, output_directory=slot.out_dir)
    slot.cand = current_fixture(slot.cand)
    pdb = tmp_path / 'native.pdb'
    pdb.write_text('ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\n')
    native = replace(record(slot, 'native', 0.01), artifacts={'pdb_path': str(pdb)})
    monkeypatch.setattr(fake_generator, 'parse_records', lambda *args: [native])
    assert controller._parse_and_archive_worker_output(slot, return_code=0, archive=archive, target=TargetConstraint('fixture', 'protein', chain_ids=['A']), auto_chain_sequence=[0], elapsed_gpu_hours=0.01, runtime_bucket_id=runtime_bucket) == 1
    [parsed] = list(archive.iter_records(type(native)))
    assert parsed.result_id == native.result_id == 'native'
    assert parsed.method_family == native.method_family == 'fake_generator'
    assert parsed.exit_status == native.exit_status == 'ok'
    assert parsed.parent_ids == native.parent_ids
    assert parsed.artifacts['pdb_path'] == native.artifacts['pdb_path']
    assert parsed.gpu_h == pytest.approx(0.01)
    assert list(archive.iter_records(ActionCandidate)) == []
    assert sum((row.gpu_h for row in archive.iter_records(type(native)))) == pytest.approx(0.01)

# --- signal --------------------------------------------------------------------

def view(evidence, cards, candidates, form):
    payload = json.loads(supervisor.build_user_prompt(evidence, cards, candidates))
    if form == 'packed':
        return json.loads(pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    if form in {'compact', 'core'}:
        _candidates(payload)
    if form == 'core':
        _core_candidates(payload)
        _core_hypotheses(payload)
    return payload

@pytest.mark.parametrize('form', ['full', 'compact', 'core', 'packed'])
def test_source_explanation_remains_exact_without_candidate_copy(campaign, form):
    (adapter, evidence, card, candidate) = compiled(campaign)
    assert len(fields(candidate)) == 7 and (not hasattr(candidate, 'expected_signal'))
    payload = view(evidence, [card], [candidate], form)
    row = payload['candidates'][0]
    assert 'expected_signal' not in row
    assert row['config_delta'] == {'num_sequences': 2}
    ref = row['hypothesis_refs'][0]
    source = next((item for item in payload['hypotheses'] if item.get('ref') == ref))
    assert source['description'] == card.description
    assert candidate_purpose(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin) == card.description

@pytest.mark.parametrize('damage', ['newer_only', 'wrong_hash', 'wrong_origin'])
def test_wrong_revision_never_borrows_latest_or_intent_copy(campaign, damage):
    (adapter, _, card, candidate) = compiled(campaign)
    newer = replace(card, description='A different later strategy')
    index = hypothesis_revision_index([newer] if damage == 'newer_only' else [card])
    if damage != 'newer_only':
        ref = candidate.hypothesis_refs[0]
        candidate = replace(candidate, hypothesis_refs=[replace(ref, row_sha256='f' * 64 if damage == 'wrong_hash' else ref.row_sha256, archive_id='22222222-2222-4222-8222-222222222222' if damage == 'wrong_origin' else ref.archive_id)])
    purpose = candidate_purpose(candidate, index, archive_id=adapter.origin)
    assert 'unavailable' in purpose
    assert purpose != card.description and purpose != newer.description
    assert candidate_source_hypotheses(candidate, index, archive_id=adapter.origin) == []

class CountedArchive:

    def __init__(self, archive):
        (self.archive, self.root, self.scans) = (archive, archive.root, 0)

    def iter_records(self, kind, **kwargs):
        self.scans += 1
        return self.archive.iter_records(kind, **kwargs)

def test_missing_sources_share_one_scan_and_keep_provided_id_authority(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    newer = replace(card, description='A later provided row retains ID-only authority')
    adapter.archive.append(newer)
    counted = CountedArchive(adapter.archive)
    second = replace(candidate, candidate_id='second-equivalent-source')
    hydrated = complete_hypothesis_sources([newer], [candidate, second], counted)
    assert counted.scans == 1
    assert hydrated == [card, newer]
    assert {item.hypothesis_id: item for item in hydrated}[card.hypothesis_id] == newer
    assert candidate_purpose(candidate, hypothesis_revision_index(hydrated), archive_id=adapter.origin) == card.description
    for form in ('full', 'core', 'packed'):
        payload = view(evidence, hydrated, [candidate], form)
        source = next((row for row in payload['hypotheses'] if row.get('ref') == candidate.hypothesis_refs[0].to_dict()))
        assert source['description'] == card.description
        assert 'expected_signal' not in payload['candidates'][0]

def test_sources_already_supplied_need_no_archive_iteration(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    counted = CountedArchive(adapter.archive)
    assert complete_hypothesis_sources([card], [candidate], counted) == [card]
    assert counted.scans == 0

def test_foreign_source_is_not_hydrated_from_same_content(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    candidate = replace(candidate, hypothesis_refs=[replace(candidate.hypothesis_refs[0], archive_id='22222222-2222-4222-8222-222222222222')])
    counted = CountedArchive(adapter.archive)
    assert complete_hypothesis_sources([], [candidate], counted) == []
    assert counted.scans == 0

@pytest.mark.parametrize('kind', ['canonical', 'canary', 'observation', 'advisory', 'unrecorded_qualification'])
def test_system_purpose_uses_existing_facts_without_id_inference(campaign, kind):
    (_, _, _, candidate) = compiled(campaign)
    candidate = replace(candidate, hypothesis_refs=[])
    if kind == 'canonical':
        candidate = replace(candidate, method_family='structure_refilter', refilter_role='canonical_score_conversion')
        assert candidate_purpose(candidate) == 'Canonical AF2 evaluation for result r.'
    elif kind == 'canary':
        candidate = replace(candidate, config_delta={'evaluator_canary_id': 'verified-input'})
        assert 'accounting only' in candidate_purpose(candidate) and 'no strict or SU' in candidate_purpose(candidate)
    elif kind == 'observation':
        candidate = replace(candidate, config_delta={'observation_id': 'o', 'kind': 'target_panel', 'protocol_id': 'panel-v1'})
        assert 'target_panel' in candidate_purpose(candidate) and 'panel-v1' in candidate_purpose(candidate)
    elif kind == 'advisory':
        candidate = replace(candidate, method_family='structure_refilter', refilter_role='parent_model_refold')
        assert 'Advisory' in candidate_purpose(candidate) and 'no canonical' in candidate_purpose(candidate)
    else:
        candidate = replace(candidate, candidate_id='qualification_fake_prefix')
        assert 'qualification' not in candidate_purpose(candidate)
    assert 'expected_signal' not in to_jsonable(candidate)

def test_normal_supervisor_decision_merged_expectation_stays_llm_authored(campaign):
    (_, _, _, candidate) = compiled(campaign)
    authored = {**_dec(candidate.candidate_id, 'exploit', 1), 'reasoning_trace': 'Compare this candidate to resolve the supplied uncertainty; check the execution-specific expected observation.'}
    authored.pop('expected_signal', None)
    [decision] = supervisor._materialize_decisions({'candidate_decisions': [authored]})
    assert decision.reasoning_trace == authored['reasoning_trace']
    assert not hasattr(decision, 'expected_signal')

def test_task_question_uses_exact_source_without_changing_numeric_request(campaign):
    from trex.tasks.runtime import request_for
    (adapter, _, card, candidate) = compiled(campaign)
    candidate = replace(candidate, method_family='rfd4_proteina', parent_result_id=None)
    control = SimpleNamespace(action_caps_s={'rfd4_proteina': 30}, queue_seconds=2, bundle=SimpleNamespace(primary_state='human', sha256='b' * 64))
    request = request_for(candidate, control, SimpleNamespace(snapshot_id='a' * 64), [], hypothesis_index=hypothesis_revision_index([card]), archive_id=adapter.origin)
    assert request.question == card.description
    assert request.cost_gpu_hours == 90 / 3600 and request.wall_seconds_bound == 90
    assert request.queue_seconds_bound == 2

def test_trace_delivers_exact_source_among_later_same_id_rows(campaign):
    (adapter, evidence, card, candidate) = compiled(campaign)
    adapter.archive.append(replace(card, description='Later same-ID row must not replace the source'))
    trace_tick = 'tick_2'
    adapter.archive.append(replace(evidence, tick_id=trace_tick))
    adapter.archive.append(candidate)
    adapter.archive.append(LaunchDecision('launch-' + candidate.candidate_id, trace_tick,
                                         candidate.candidate_id, 'selected', None, 'fixture'))
    [trace] = decision_trace(adapter.archive.root, limit=1)
    rows = {row['candidate_id']: row for row in trace['launches']}
    assert 'expected_signal' not in rows[candidate.candidate_id]
    assert rows[candidate.candidate_id]['hypothesis_refs'] == [ref.to_dict() for ref in candidate.hypothesis_refs]
    source = next(row for row in trace['hypotheses']
                  if row.get('ref') == candidate.hypothesis_refs[0].to_dict())
    assert source['description'] == card.description

def test_parent_refold_preserves_source_explanation_before_generic_factual_purpose(campaign):
    (adapter, _, card, candidate) = compiled(campaign)
    candidate = replace(candidate, method_family='structure_refilter', refilter_role='parent_model_refold')
    assert candidate_purpose(candidate, hypothesis_revision_index([card]), archive_id=adapter.origin) == card.description
    assert 'Advisory structure refold' in candidate_purpose(replace(candidate, hypothesis_refs=[]))

# --- supervisor mode -----------------------------------------------------------

def _mode_candidate(**changes):
    return replace(ActionCandidate('source-candidate', [], None, 'boltzgen', {}), **changes)

def selected(candidate, mode):
    return LaunchDecision('actual-launch', 'tick9', candidate.candidate_id, 'selected', mode, 'Actual selected execution')

@pytest.mark.parametrize('launch_mode', [None, 'exploit', 'rescue', 'explore', 'chain_refilter', 'required_assessment'])
def test_current_dispatch_links_mode_without_storing_a_copy(launch_mode):
    candidate = _mode_candidate()
    launch = selected(candidate, launch_mode)
    meta = _dispatch_record_metadata(cand=candidate)
    assert 'supervisor_mode' not in meta
    row = DispatchRecord('D', 'tick', candidate.candidate_id, 'started', launch_id=launch.launch_id)
    assert dispatch_mode(row, unambiguous_launch_index([launch])) == launch_mode
    assert 'supervisor_mode' not in to_jsonable(candidate)

def test_required_esm_child_keeps_format_and_real_unavailability_check(monkeypatch):
    from trex.methods import scheduling
    source = _mode_candidate()
    cap = SimpleNamespace(family='esmfold2_full', availability='available', runtime_bucket_id='rb_esm', default_operator_id='esm', default_lane_id='esm', default_cost_class='diagnostic')
    monkeypatch.setattr(scheduling, 'default_registry', lambda : SimpleNamespace(get=lambda family: cap))
    parent = ResultRecord('canonical-parent', [source.candidate_id], 'fixture', 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 3.0, 'binder_scRMSD': 1.0},   0.1, 'ok', artifacts={'pdb_path': 'parent.pdb'})
    (child,) = scheduling.required_esm_candidates([parent], source=source)
    assert type(child) is ActionCandidate
    assert not hasattr(child, 'feasibility')
    cap.availability = 'unavailable'
    reasons = []
    assert scheduling.required_esm_candidates([parent], source=source, rejections=reasons) == []
    assert len(reasons) == 1 and 'unavailable' in reasons[0]['reason']

def test_canonical_child_preserves_source_format_and_restart_identity(bridge, monkeypatch):
    (adapter, generator) = _admit_fixture_parent(bridge)
    source = ActionCandidate(**{f.name: getattr(generator, f.name, []) for f in fields(ActionCandidate)})
    state = deepcopy(adapter.ledger._read_view())
    queued = [item for item in state['obligations'].values() if item['status'] == 'queued']
    assert queued
    for item in queued:
        state['batches'][item['batch_id']]['approved_candidate'] = to_jsonable(source)
    monkeypatch.setattr(adapter.ledger, '_read_view', lambda : state)
    (child,) = adapter.evaluation_candidates()
    assert type(child) is ActionCandidate
    queue_twice(adapter, child)
