"""Independent pre-execution and source-owner boundaries for current candidates.

These CPU fixtures qualify record/decision connections only; no predictor, provider
or biological performance is exercised.
"""

from trex.tests.fixtures.campaign_control import bridge
from copy import deepcopy
from dataclasses import fields, replace
import json
from types import SimpleNamespace
import pytest
from trex import campaign_contract, supervisor
from trex.candidate_execution import runtime_bucket_for
from trex.execution import campaign_runtime as runtime
from trex.execution.control_actions import apply_actions, record_rejections, rejection_rows
from trex.execution.dispatch import PermanentDispatchSkip
from trex.execution.result_processing import OutputParserRegistry, WorkerOutputRequest, process_worker_output
from trex.llm.context_packing import _candidates, _core_candidates, _core_task_context, pack_request
from trex.methods.resolve import RESOLVED_METHODS_FILE, RESOLVED_SCHEMA
from trex.schemas import ActionCandidate, ResultRecord, SupervisorOutput, TargetConstraint, to_jsonable
from trex.tests.fixtures.candidate_hypothesis_runtime import compiled
from trex.tests.fixtures.campaign_control import action, campaign, launch

def view(evidence, card, candidate, form):
    payload = json.loads(supervisor.build_user_prompt(evidence, [card], [candidate]))
    if form == 'packed':
        return json.loads(pack_request(payload, campaign_contract.system_prompt('supervisor'), role='supervisor')['validation_payload'])
    if form in {'compact', 'core'}:
        _candidates(payload)
    if form == 'core':
        _core_candidates(payload)
        _core_task_context(payload)
    return payload

def projected_with_capabilities(adapter, evidence, capabilities, monkeypatch):
    """Use the real projection owner, retaining its snapshot and context hash checks."""
    monkeypatch.setattr(runtime, 'capabilities', lambda _: deepcopy(capabilities))
    clean = replace(evidence, task_context={})
    context = runtime.project(adapter, clean)
    assert campaign_contract.shared_context(replace(clean, task_context=context)) == context
    return replace(clean, task_context=context)

from trex.tests.fixtures.feasibility_authority import adaptive_checked_campaign  # noqa: F401


def test_core_packing_preserves_other_existing_null_displays():
    payload = {'candidates': [{'candidate_id': 'current-display', 'method_family': 'rfd4_proteina', 'config_delta': {}, 'intent_contract': {}}]}
    _core_candidates(payload)
    row = payload['candidates'][0]
    assert 'feasibility_ok' not in row
    assert 'feasibility_reasons' not in row
    for key in ('parent_result_id', 'subject_ref', 'recorded_setup_history'):
        assert key in row and row[key] is None

@pytest.mark.parametrize('damage, expected', [('bad_parameters', 'native_parameter_invalid'), ('unavailable', 'method_unavailable'), ('unknown_method', 'method_unavailable'), ('missing_parent', 'execution_parent_missing'), ('foreign_parent', 'execution_parent_invalid')])
def test_actual_build_rejects_bad_proposals_before_a_worker_candidate(campaign, monkeypatch, damage, expected):
    (adapter, evidence, card, _) = compiled(campaign)
    context = deepcopy(evidence.task_context)
    if damage == 'bad_parameters':
        card = replace(card, proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 0}}])
    elif damage == 'unavailable':
        context['capabilities']['proteinmpnn_redesign']['executable'] = False
    elif damage == 'unknown_method':
        context['capabilities'].pop('proteinmpnn_redesign')
    elif damage == 'missing_parent':
        card = replace(card, comparison_refs=[])
    else:
        foreign = {**context['input_rows'][0]['ref'], 'archive_id': '22222222-2222-4222-8222-222222222222'}
        card = replace(card, proposals=[{**card.proposals[0], 'execution_parent_ref': foreign}])
    if damage in {'unavailable', 'unknown_method'}:
        evidence = projected_with_capabilities(adapter, evidence, context['capabilities'], monkeypatch)
    (created, rejected) = campaign_contract.build_with_rejections([card], evidence)
    assert created == [] and len(rejected) == 1
    assert rejected[0].code == expected
    assert rejected[0].reason

def test_build_cannot_turn_an_absent_runtime_bucket_into_a_pass(campaign, monkeypatch):
    (adapter, evidence, card, _) = compiled(campaign)
    context = deepcopy(evidence.task_context)
    context['capabilities']['proteinmpnn_redesign']['runtime_bucket_id'] = None
    evidence = projected_with_capabilities(adapter, evidence, context['capabilities'], monkeypatch)
    (created, rejected) = campaign_contract.build_with_rejections([card], evidence)
    assert created == [] and len(rejected) == 1
    assert 'runtime' in (rejected[0].code + ' ' + rejected[0].reason).lower()

@pytest.mark.parametrize('form', ['full', 'core', 'packed'])
def test_build_failure_feedback_reaches_roles_without_candidate_reason_copy(campaign, form):
    (adapter, evidence, card, candidate) = compiled(campaign)
    bad = replace(card, hypothesis_id='rejected-configuration', proposals=[{'method_family': 'proteinmpnn_redesign', 'config_delta': {'num_sequences': 0}}])
    adapter.archive.append(bad)
    (created, rejected) = campaign_contract.build_with_rejections([bad], evidence)
    assert created == []
    rows = rejection_rows(adapter, evidence.task_context, rejected, role='planner', stage='build', decision_id='feasibility-feedback', attempt=0)
    record_rejections(adapter, rows)
    context = runtime.project(adapter, replace(evidence, task_context={}))
    latest = replace(evidence, task_context=context)
    payload = view(latest, card, candidate, form)
    assert 'native_parameter_invalid' in json.dumps(payload)
    assert rows[0]['dispatch_authorized'] is False
    assert rows[0]['transaction_committed'] is False
    assert 'feasibility_reasons' not in payload['candidates'][0]

def test_exhausted_budget_still_rejects_before_reservation(campaign):
    (adapter, evidence, _, candidate) = compiled(campaign)
    before = adapter.ledger.read()
    with pytest.raises(ValueError, match='ceiling'):
        apply_actions(adapter, evidence.task_context, [action(evidence, candidate, budget=100)], [candidate], decision_id='feasibility-no-budget', selected_launches=[launch(candidate)])
    assert adapter.ledger.read() == before

@pytest.mark.parametrize('damage', ['approved_config', 'input_file'])
def test_actual_guarded_dispatch_rejects_changed_inputs_before_launch(campaign, tmp_path, monkeypatch, damage):
    (adapter, evidence, _, candidate) = compiled(adaptive_checked_campaign(campaign, tmp_path, monkeypatch))
    apply_actions(adapter, evidence.task_context, [action(evidence, candidate)], [candidate], decision_id='feasibility-approval', selected_launches=[launch(candidate)])
    approved = adapter.ledger.read()['batches'][candidate.candidate_id]['approved_candidate']
    from trex.record_reconstruction import _reconstruct
    candidate = _reconstruct(ActionCandidate, approved)
    if damage == 'approved_config':
        candidate = replace(candidate, config_delta={**candidate.config_delta, 'num_sequences': 3})
    else:
        adapter.target_pdb.write_text(adapter.target_pdb.read_text() + '\nREMARK changed after approval\n')
    calls = []
    with pytest.raises(PermanentDispatchSkip, match='dispatch_validation_failed'):
        adapter.guarded_dispatch(candidate, lambda : calls.append('worker-started'))
    assert calls == []

def write_frozen_bucket(root, family, bucket):
    body = {'schema': RESOLVED_SCHEMA, 'methods': {family: {'spec': {'capability': {'runtime_bucket_id': bucket}}}}}
    (root / RESOLVED_METHODS_FILE).write_text(json.dumps(body))

def test_runtime_label_comes_from_frozen_run_binding_not_mutable_registry(campaign, tmp_path, monkeypatch):
    import trex.capability_registry as capabilities
    from trex.methods.registry import MethodRegistry
    (_, _, _, candidate) = compiled(campaign)
    write_frozen_bucket(tmp_path, candidate.method_family, 'rb_actual_frozen_run')
    before = (tmp_path / RESOLVED_METHODS_FILE).read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError('A result must not resolve its runtime label through the current registry')
    monkeypatch.setattr(capabilities, 'default_registry', forbidden)
    monkeypatch.setattr(MethodRegistry, 'discover', forbidden)
    assert runtime_bucket_for(candidate, archive_root=tmp_path) == 'rb_actual_frozen_run'
    assert (tmp_path / RESOLVED_METHODS_FILE).read_bytes() == before

@pytest.mark.parametrize('damage', ['no_document', 'missing_family', 'missing_bucket'])
def test_missing_runtime_binding_has_no_generic_fallback(campaign, tmp_path, damage):
    (_, _, _, candidate) = compiled(campaign)
    if damage == 'missing_family':
        write_frozen_bucket(tmp_path, 'other_family', 'rb_other')
    elif damage == 'missing_bucket':
        write_frozen_bucket(tmp_path, candidate.method_family, None)
    with pytest.raises(ValueError):
        runtime_bucket_for(candidate, archive_root=tmp_path)

def test_actual_parser_receives_explicit_runtime_context_without_candidate_copy(campaign, tmp_path, monkeypatch):
    (_, _, _, candidate) = compiled(campaign)
    observed = []

    def parse(output, context):
        observed.append(context.runtime_bucket_id)
        return []
    request = WorkerOutputRequest(candidate, tmp_path, TargetConstraint(target_id='runtime-fixture', target_class='test'), 'runtime-fixture', runtime_bucket_id='rb_actual_launch_context')
    monkeypatch.setattr('trex.execution.result_processing._parse_output_directory', lambda **kw: parse(kw['output_directory'], kw['parser_context']))
    processed = process_worker_output(request, parser_registry=OutputParserRegistry())
    assert processed.parser_context.runtime_bucket_id == 'rb_actual_launch_context'
    assert observed == ['rb_actual_launch_context']
    assert 'feasibility' not in to_jsonable(candidate)
    assert 'runtime_bucket_id' not in to_jsonable(candidate)

@pytest.mark.parametrize('availability', ['available', 'degraded', 'unavailable'])
def test_required_esm_availability_is_checked_before_new_candidate_creation(tmp_path, monkeypatch, availability):
    from trex.methods import scheduling
    capability = SimpleNamespace(family='esmfold2_full', availability=availability, runtime_bucket_id='rb_esmfold2_frozen')
    monkeypatch.setattr(scheduling, 'default_registry', lambda : SimpleNamespace(get=lambda _: capability))
    parent = ResultRecord('canonical-parent', ['generator'], 'fixture', 'structure_refilter',  {'pLDDT': 95.0, 'iPAE': 0.15, 'binder_scRMSD': 0.5},   0.01, 'ok', artifacts={'pdb_path': str(tmp_path / 'parent.pdb')})
    result = scheduling.required_esm_candidates([parent])
    if availability == 'available':
        assert len(result) == 1 and type(result[0]) is ActionCandidate
        assert not hasattr(result[0], 'feasibility')
    else:
        assert result == []


def test_repeated_runtime_lookups_do_not_copy_the_full_frozen_document(campaign, tmp_path, monkeypatch):
    from trex.proton import cache
    (_, _, _, candidate) = compiled(campaign)
    write_frozen_bucket(tmp_path, candidate.method_family, 'rb_shared_frozen_source')
    original = cache.copy.deepcopy
    copied = []

    def observed(value, *args, **kwargs):
        if isinstance(value, dict) and value.get('schema') == RESOLVED_SCHEMA:
            copied.append(value)
        return original(value, *args, **kwargs)
    monkeypatch.setattr(cache.copy, 'deepcopy', observed)
    for index in range(20):
        current = replace(candidate, candidate_id=f'different-candidate-{index}')
        assert runtime_bucket_for(current, archive_root=tmp_path) == 'rb_shared_frozen_source'
    assert len(copied) <= 1

def test_actual_controller_canonical_parser_uses_its_frozen_runtime_source(tmp_path, campaign, monkeypatch):
    from trex import controller
    from trex.archive import Archive
    (_, _, _, candidate) = compiled(campaign)
    candidate = replace(candidate, candidate_id='explicit-public-evaluation', hypothesis_refs=[], method_family='structure_refilter', refilter_role='canonical_score_conversion', parent_result_id='generated-source', config_delta={}, intent_contract={})
    archive = Archive(tmp_path)
    archive.append(ResultRecord('generated-source', ['generator'], 'fixture', 'rfd4_proteina',  {},   0.1, 'ok'))
    write_frozen_bucket(tmp_path, 'structure_refilter', 'rb_frozen_explicit_evaluation')
    before = (tmp_path / 'result_records.jsonl').read_bytes()
    output = tmp_path / 'worker-output'
    output.mkdir()
    slot = controller._WorkerSlot(slot_id=0, gpu_id='fixture')
    (slot.cand, slot.out_dir) = (candidate, output)
    (slot.parent_result_id, slot.tick_id) = ('generated-source', 'runtime-source-boundary')
    observed = []

    class ReachedParserBoundary(Exception):
        pass

    def observe(request, *, parser_registry):
        observed.append(request.runtime_bucket_id)
        raise ReachedParserBoundary
    monkeypatch.setattr(controller, 'process_worker_output', observe)
    with pytest.raises(ReachedParserBoundary):
        controller._parse_and_archive_worker_output_unchecked(slot, return_code=0, archive=archive, target=TargetConstraint(target_id='fixture', target_class='test'), auto_chain_sequence=[0])
    assert observed == ['rb_frozen_explicit_evaluation']
    assert (tmp_path / 'result_records.jsonl').read_bytes() == before

def test_runtime_launch_metadata_cannot_relabel_a_foreign_candidate(campaign, tmp_path):
    (_, _, _, candidate) = compiled(campaign)
    (tmp_path / 'launch.json').write_text(json.dumps({'candidate_id': 'some-other-candidate', 'family': candidate.method_family, 'method_definition': {'family': candidate.method_family, 'runtime_bucket_id': 'rb_foreign'}}))
    with pytest.raises(ValueError, match='different candidate or method'):
        runtime_bucket_for(candidate, output_directory=tmp_path)

def supervisor_for(evidence, candidate):
    from trex.schemas import CandidateDecision
    d = CandidateDecision(candidate.candidate_id, 'exploit', ['evidence'], 1, 'Measured parent; test this bounded next design.')
    return SupervisorOutput(True, False,  None, {'exploit': 1.0, 'rescue': 0.0, 'explore': 0.0}, [d], 'Fixture review', '{}', {'resolved_model_status': 'verified'}, [action(evidence, candidate)])

@pytest.mark.parametrize('form', ['full', 'compact', 'core', 'packed'])
def test_current_role_views_have_no_invented_boolean_or_empty_reason_snapshot(campaign, form):
    (_, evidence, card, candidate) = compiled(campaign)
    assert not hasattr(candidate, 'feasibility')
    row = view(evidence, card, candidate, form)['candidates'][0]
    assert 'feasibility_ok' not in row and 'feasibility_reasons' not in row
    assert 'feasibility' not in to_jsonable(candidate)

def test_current_valid_candidate_does_not_grant_capacity(campaign):
    (_, evidence, _, candidate) = compiled(campaign)
    (selected, _) = campaign_contract.select_launches(evidence, [candidate], supervisor_for(evidence, candidate), slots=0, tick_id='no-capacity', fallback_reason=None)
    assert selected == []
