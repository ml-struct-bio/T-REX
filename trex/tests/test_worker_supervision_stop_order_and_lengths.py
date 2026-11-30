"""Worker supervision, length-domain and native AF2 boundaries.

Saved historical example declarations remain read-only; they must not bypass
the current requirement for an explicitly prepared controller configuration.
"""
from __future__ import annotations
from trex.schemas import ActionCandidate
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from trex.execution.adaptive_progress import AdaptiveDecision, AdaptiveTimeoutConfig, ProgressEvidence
from trex.execution.worker_supervision import WorkerSupervisionDependencies, drain_worker_slots, supervise_worker_slots
from trex.length_policy import D28_SOURCE, LengthDomain, LengthPolicyError, resolve_request
from trex.tests.fixtures.worker_supervision import FakeProcess, _worker_slot
ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_LLM_PROFILES = ('target_frame_campaign', 'structural_campaign')

@pytest.fixture
def legacy(monkeypatch):
    for name in ('TREX_CAMPAIGN_GOAL_PROFILE', 'TREX_POLICY_MODE', 'TREX_ADAPTIVE_TIMEOUT', 'TREX_COMPLEXA_REFINEMENT_EXTENSION', 'TREX_WORKER_TIMEOUT_S', 'TREX_AF2_PROTOCOL', 'TREX_BINDER_LENGTH_REQUEST', 'TREX_BINDER_LENGTH_LIMITS'):
        monkeypatch.delenv(name, raising=False)

def _ordered_dependencies(order: list[str], *, ceiling: float=100.0, **extra):

    def parse(slot, **kwargs):
        order.append('parse')
        return 1
    return WorkerSupervisionDependencies(parse_worker_output=MagicMock(side_effect=parse), record_parse_failure=MagicMock(), parse_incremental_output=MagicMock(return_value=0), resolve_hard_ceiling_seconds=lambda family: ceiling, terminate_worker_process=MagicMock(side_effect=lambda proc: order.append('terminate')), **extra)

def _timeout(order, *, clock=lambda : 200.0, adaptive=None, out_dir=None, **extra):
    slot = _worker_slot('complexa_beam', FakeProcess(return_code=None), launched_at=0.0)
    if out_dir is not None:
        slot.out_dir = out_dir
    dependencies = _ordered_dependencies(order, **extra)
    report = supervise_worker_slots([slot], archive=object(), target=MagicMock(target_id='t'), auto_chain_sequence=[0], dependencies=dependencies, clock=clock, adaptive_config=adaptive or AdaptiveTimeoutConfig())
    return (slot, dependencies, report)

@pytest.mark.parametrize('profile', CAMPAIGN_LLM_PROFILES)
def test_campaign_timeout_stops_writer_before_final_parse(legacy, monkeypatch, profile):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    order: list[str] = []
    (slot, _, report) = _timeout(order)
    assert report.timed_out_workers == 1
    assert order == ['terminate', 'parse']
    assert not slot.busy

def test_adaptive_timeout_opt_in_keeps_stop_writer_first(legacy, monkeypatch, tmp_path):
    evidence = ProgressEvidence(3, 3, 0, 190.0, False, 0, None)
    monkeypatch.setattr('trex.execution.worker_supervision.read_progress', lambda *a, **k: evidence)
    monkeypatch.setattr('trex.execution.adaptive_progress.result_progress', lambda *a, **k: evidence)
    monkeypatch.setattr('trex.execution.worker_supervision.adaptive_timeout_decision', lambda **k: AdaptiveDecision('adaptive-stale', 'stale', 150.0, 0.0, evidence))
    order: list[str] = []
    (slot, _, report) = _timeout(order, adaptive=AdaptiveTimeoutConfig(enabled=True), out_dir=tmp_path)
    assert report.timed_out_workers == 1
    assert order == ['terminate', 'parse']
    assert not slot.busy

def test_gate_matches_original_clock_gate(legacy, monkeypatch):
    # The default salvage_before_stop hook is checked directly.
    default_hook = _ordered_dependencies([]).salvage_before_stop
    assert default_hook(SimpleNamespace(_sequence_tranche_controller=object())) is False
    monkeypatch.setenv('TREX_POLICY_MODE', 'task_portfolio')
    assert default_hook(object()) is False
    monkeypatch.delenv('TREX_POLICY_MODE')
    for profile in CAMPAIGN_LLM_PROFILES:
        monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
        assert default_hook(object()) is False

def test_tranche_lease_hook_keeps_stop_writer_first(legacy):
    order: list[str] = []
    (_, _, report) = _timeout(order, salvage_before_stop=lambda archive: False)
    assert report.timed_out_workers == 1 and order == ['terminate', 'parse']

def _drain(order, *, reason='', dependencies=None):
    slot = _worker_slot('boltzgen', FakeProcess(return_code=None, wait_times_out=True), launched_at=0.0)
    dependencies = dependencies or _ordered_dependencies(order)
    report = drain_worker_slots([slot], grace_seconds_per_slot=60.0, archive=object(), target=MagicMock(target_id='t'), auto_chain_sequence=[0], dependencies=dependencies, clock=lambda : 3600.0, operator_shutdown_reason=reason)
    return (slot, report)

def test_drain_operator_stop_and_campaign_stop_writer_first(legacy, monkeypatch):
    order: list[str] = []
    (slot, _) = _drain(order, reason='controller received signal 15')
    assert order == ['terminate', 'parse'] and (not slot.busy)
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    order.clear()
    _drain(order)
    assert order == ['terminate', 'parse']

def test_drain_without_hook_is_original_public_order(legacy, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    order: list[str] = []
    bare = SimpleNamespace(parse_worker_output=lambda slot, **kwargs: order.append('parse') or 0, record_parse_failure=MagicMock(), terminate_worker_process=lambda proc: order.append('terminate'))
    _drain(order, dependencies=bare)
    assert order == ['parse', 'terminate']
BC1_NATIVE = LengthDomain(40, 200, 'capability_registry.allowed_params')  # a wider native range than BC2_NATIVE
BC2_NATIVE = LengthDomain(60, 150, 'capability_registry.allowed_params (BindCraft2 method.json)')
PLUGIN_NATIVE = LengthDomain(10, 250, 'plugin_manifest')
UNLISTED = 'example_unlisted_target'

def _d28_recorded(request):
    record = request.receipt['d28_search_domain']
    assert record['range'] == [80, 150] and record['source'] == D28_SOURCE
    assert record['decision'] == 'default_search_domain' and record['target_specific_entry'] is False
    return record

def test_rfd3_unlisted_campaign_target_gets_recorded_campaign_length_domain(legacy):
    request = resolve_request('rfdiffusion3', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE, campaign=LengthDomain(10, 250, 'execution.binder_length_limits'))
    assert request.requested == (80, 150)
    assert request.receipt['request'] == {'range': [80, 150], 'source': D28_SOURCE}
    assert request.receipt['request_source'] == 'd28_search_domain'
    _d28_recorded(request)

def test_bc2_without_bounds_is_campaign_length_intersected_with_method_domains(legacy):
    request = resolve_request('bindcraft2', target_id=UNLISTED, table={}, native=BC2_NATIVE, qualified=LengthDomain(90, 200, 'qualification_receipt'))
    assert request.requested == (90, 150)
    assert request.receipt['narrowed_from_request'] is True
    _d28_recorded(request)

def test_bc2_one_sided_request_is_combined_with_campaign_length_then_validated(legacy):
    request = resolve_request('bindcraft2', target_id=UNLISTED, table={}, native=BC1_NATIVE, config_delta={'target_length_min': 100})
    assert request.requested == (100, 150)
    assert request.receipt['request_source'] == 'candidate_partial'
    assert request.receipt['request']['source'] == f'candidate.config_delta(partial)+{D28_SOURCE}'
    _d28_recorded(request)
    with pytest.raises(LengthPolicyError, match='inverted'):
        resolve_request('bindcraft2', target_id=UNLISTED, table={}, native=BC1_NATIVE, config_delta={'target_length_max': 70})
    with pytest.raises(LengthPolicyError, match='never clipped'):
        resolve_request('bindcraft2', target_id=UNLISTED, table={}, native=BC1_NATIVE, config_delta={'target_length_min': 30})

def test_pxdesign_needs_an_exact_llm_length_inside_campaign_length_no_midpoint(legacy, monkeypatch):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'target_frame_campaign')
    with pytest.raises(LengthPolicyError, match='exact_length_required') as error:
        resolve_request('pxdesign', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE)
    assert D28_SOURCE in str(error.value) and 'binder_length' in str(error.value)
    chosen = resolve_request('pxdesign', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE, config_delta={'binder_length': 100})
    assert chosen.requested == (100, 100)
    assert chosen.receipt['exact_choice'] == {'rule': 'candidate_exact_request', 'parameter': 'binder_length', 'from': [80, 150], 'chosen': 100}
    _d28_recorded(chosen)
    for outside in (79, 151):
        with pytest.raises(LengthPolicyError, match='never clipped'):
            resolve_request('pxdesign', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE, config_delta={'binder_length': outside})
    with pytest.raises(LengthPolicyError, match='integer'):
        resolve_request('pxdesign', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE, config_delta={'binder_length': 100.5})

def test_explicit_campaign_request_or_table_entry_still_wins(legacy, monkeypatch):
    table = {UNLISTED: (70, 90)}
    entry = resolve_request('rfdiffusion3', target_id=UNLISTED, table=table, native=PLUGIN_NATIVE)
    assert entry.requested == (70, 90) and entry.receipt['request_source'] == 'per_target_table'
    assert 'd28_search_domain' not in entry.receipt
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', json.dumps({'default': [60, 120], 'pxdesign': [95, 95]}))
    declared = resolve_request('rfdiffusion3', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE)
    assert declared.requested == (60, 120) and declared.receipt['request_source'] == 'campaign_declaration'
    assert 'd28_search_domain' not in declared.receipt
    px = resolve_request('pxdesign', target_id=UNLISTED, table={}, native=PLUGIN_NATIVE)
    assert px.requested == (95, 95) and 'd28_search_domain' not in px.receipt

def _bindcraft2_dispatch(tmp_path, delta=None):
    from trex.archive import Archive
    from trex.controller import _dispatch_candidate_to_gpu
    from trex.schemas import ActionCandidate, TargetConstraint
    candidate = ActionCandidate(candidate_id='cand-d28', parent_result_id=None, method_family='bindcraft2', config_delta=dict(delta or {}), hypothesis_refs=[])
    return _dispatch_candidate_to_gpu(candidate, gpu_id='0', archive=Archive(tmp_path / 'archive'), target=TargetConstraint(UNLISTED, 'receptor', chain_ids=['A']), target_pdb='/tmp/target.pdb', round_id=1, archive_root=tmp_path / 'archive')

def _declared_bindcraft2_receipt(tmp_path, length_domain=(60, 160)):
    """Active tranche fixture whose BindCraft2 receipt declares its qualified length domain."""
    receipt = tmp_path / 'bindcraft2_qualification.json'
    receipt.write_text(json.dumps({'length_domain': {'minimum': length_domain[0], 'maximum': length_domain[1]}}))
    config = {'campaign': {'capabilities': {'bindcraft2': {'qualification_receipt': str(receipt)}}}}
    return SimpleNamespace(config=config, guarded_dispatch=lambda cand, launch: launch())

@pytest.mark.parametrize('profile', CAMPAIGN_LLM_PROFILES)
def test_campaign_dispatch_launches_with_recorded_campaign_length_domain(legacy, monkeypatch, tmp_path, profile):
    from trex.controller import LENGTHS_PER_TARGET
    assert UNLISTED not in LENGTHS_PER_TARGET
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    with patch('trex.controller._exec_extension_async', return_value=(MagicMock(name='proc'), tmp_path / 'o')) as launch, patch('trex.controller.active_tranches', return_value=_declared_bindcraft2_receipt(tmp_path)):
        assert _bindcraft2_dispatch(tmp_path, {'target_length_max': 120}) is not None
    assert tuple(launch.call_args.args[1].length_range) == (80, 120)
    receipt = json.loads(next((tmp_path / 'archive').rglob('trex_length_request.json')).read_text())
    assert receipt['profile'] == 'campaign' and receipt['effective']['range'] == [80, 120]
    assert receipt['qualified_domain']['range'] == [60, 160]
    assert receipt['d28_search_domain']['source'] == D28_SOURCE
    assert receipt['d28_search_domain']['target_specific_entry'] is False


def _complexa_command():
    from trex.backends.complexa import build_complexa_shell_command
    return build_complexa_shell_command(repo=Path('/r'), python=Path('/p'), overrides=[])
STRICT = 'export TREX_AF2_STRICT_VERIFICATION=1 &&'

@pytest.mark.parametrize('profile,protocol,strict', [('target_frame_campaign', 'af2_legacy_refold', True), ('target_frame_campaign', 'af2_refold', True), ('structural_campaign', None, True)])
def test_complexa_strict_verification_rule(legacy, monkeypatch, profile, protocol, strict):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', profile)
    if protocol is not None:
        monkeypatch.setenv('TREX_AF2_PROTOCOL', protocol)
    assert (STRICT in _complexa_command()) is strict

def test_unknown_af2_protocol_fails_closed(legacy, monkeypatch):
    monkeypatch.setenv('TREX_AF2_PROTOCOL', 'unknown_protocol_v3')
    with pytest.raises(ValueError, match='TREX_AF2_PROTOCOL'):
        _complexa_command()
