"""Length policy: explicit per-method domains, intersection, recorded requests."""
from __future__ import annotations
from trex.schemas import ActionCandidate
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from trex.length_policy import LengthDomain, LengthPolicyError, complexa_registry_domain, parse_request_declaration, qualified_domain, qualified_domain_from_config, resolve_request
BC1_NATIVE = LengthDomain(40, 200, 'capability_registry.allowed_params')
from trex.tests.fixtures.fake_generator_plugin import fake_generator  # noqa: F401
PLUGIN_NATIVE = LengthDomain(10, 250, 'plugin_manifest')

_COMMON_EXECUTION = {"tranche_config_path": str(Path(__file__).resolve().parents[2] / "config/campaigns/structural.template.json")}

def test_campaign_never_uses_hidden_unlisted_target_default(monkeypatch):
    monkeypatch.delenv('TREX_BINDER_LENGTH_REQUEST', raising=False)
    resolved = resolve_request('rfdiffusion3', target_id='TRIMER_SITE_LOWER', table={}, native=PLUGIN_NATIVE)
    assert resolved.requested == (80, 150)
    assert resolved.receipt['request_source'] == 'd28_search_domain'
    assert resolved.receipt['d28_search_domain']['target_specific_entry'] is False

def test_declared_request_is_intersected_and_narrowing_recorded(monkeypatch):
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', json.dumps({'default': [60, 120], 'pxdesign': [80, 80]}))
    request = resolve_request('bindcraft2', target_id='t', table={}, native=LengthDomain(25, 250, 'method.json'), campaign=LengthDomain(70, 250, 'execution.binder_length_limits'))
    assert request.requested == (70, 120)
    assert request.receipt['narrowed_from_request'] is True
    assert request.receipt['campaign_search_domain']['range'] == [70, 250]
    assert request.receipt['submission_eligibility']['applied_at'] == 'export_only_never_narrows_generation'
    px = resolve_request('pxdesign', target_id='t', table={}, native=PLUGIN_NATIVE)
    assert px.requested == (80, 80) and px.receipt['request']['source'].endswith('[pxdesign]')

def test_empty_intersection_fails_with_every_layer_named(monkeypatch):
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[150, 200]')
    with pytest.raises(LengthPolicyError, match='empty_length_intersection') as error:
        resolve_request('rfdiffusion3', target_id='t', table={}, native=PLUGIN_NATIVE, qualified=LengthDomain(80, 80, 'qualification_receipt.length_domain'))
    assert 'qualification_receipt.length_domain=80..80' in str(error.value)

def test_exact_length_method_gets_one_length_or_fails_no_hidden_midpoint(monkeypatch):
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[60, 120]')
    with pytest.raises(LengthPolicyError, match='exact_length_required'):
        resolve_request('pxdesign', target_id='t', table={}, native=PLUGIN_NATIVE)

def test_candidate_request_is_validated_never_clipped(monkeypatch):
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[80, 80]')
    ok = resolve_request('bindcraft2', target_id='t', native=BC1_NATIVE, config_delta={'target_length_min': 60, 'target_length_max': 120})
    assert ok.requested == (60, 120) and ok.receipt['request_source'] == 'candidate'
    with pytest.raises(LengthPolicyError, match='never clipped'):
        resolve_request('bindcraft2', target_id='t', native=BC1_NATIVE, config_delta={'target_length_min': 30, 'target_length_max': 60})
    with pytest.raises(LengthPolicyError, match='never clipped'):
        resolve_request('bindcraft2', target_id='t', native=BC1_NATIVE, campaign=LengthDomain(50, 100, 'execution.binder_length_limits'), config_delta={'target_length_min': 60, 'target_length_max': 120})

def test_complexa_registry_is_the_request_and_must_be_admissible(tmp_path, monkeypatch):
    registry = tmp_path / 'configs/targets/targets_dict.yaml'
    registry.parent.mkdir(parents=True)
    registry.write_text('target_dict_cfg:\n  TRIMER_SITE_LOWER:\n    binder_length: [80, 80]\n')
    native = complexa_registry_domain(tmp_path, 'TRIMER_SITE_LOWER')
    assert native == LengthDomain(80, 80, 'complexa_native_registry:TRIMER_SITE_LOWER')
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[60, 120]')
    request = resolve_request('complexa_beam', target_id='TRIMER_SITE_LOWER', complexa_registry=native)
    assert request.requested == (80, 80) and request.receipt['registry_within_declared_domains'] is True
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[90, 120]')
    with pytest.raises(LengthPolicyError, match='complexa_registry_outside_declared_domains'):
        resolve_request('complexa_beam', target_id='TRIMER_SITE_LOWER', complexa_registry=native)
    with pytest.raises(LengthPolicyError, match='complexa_registry_length_unavailable'):
        resolve_request('complexa_beam', target_id='other', complexa_registry=None)

def test_qualified_domain_comes_from_receipts(tmp_path):
    assert qualified_domain({'length_domain': {'minimum': 80, 'maximum': 80}}) == LengthDomain(80, 80, 'qualification_receipt.length_domain')
    rules = {'native_parameters': {'target_length_min': {'type': 'integer', 'minimum': 60, 'maximum': 100}, 'target_length_max': {'type': 'integer', 'minimum': 80, 'maximum': 120}}}
    assert qualified_domain(rules).as_dict()['range'] == [60, 120]
    assert qualified_domain({'native_parameters': {'num_samples': {'minimum': 1}}}) is None
    receipt = tmp_path / 'q.json'
    receipt.write_text(json.dumps({'length_domain': {'minimum': 80, 'maximum': 80}}))
    config = {'campaign': {'capabilities': {'pxdesign': {'qualification_receipt': str(receipt)}}}}
    assert qualified_domain_from_config(config, 'pxdesign')[1] == 'declared'
    assert qualified_domain_from_config(config, 'rfdiffusion3') == (None, 'no_qualification_receipt_configured')

def test_execution_config_declares_and_exports_length_request():
    from trex.campaign.execution_policy import ExecutionConfig
    config = ExecutionConfig.parse({**_COMMON_EXECUTION, 'binder_length_request': {'default': [60, 120], 'pxdesign': [80, 80]}, 'binder_length_limits': [10, 250]})
    env = config.environment()
    assert json.loads(env['TREX_BINDER_LENGTH_REQUEST']) == {'default': [60, 120], 'pxdesign': [80, 80]}
    assert ExecutionConfig.parse({**_COMMON_EXECUTION, }).environment()['TREX_BINDER_LENGTH_REQUEST'] == ''
    for bad in ([120, 60], [5, 80], {'pxdesign': [80]}, '80'):
        with pytest.raises(ValueError):
            ExecutionConfig.parse({**_COMMON_EXECUTION, 'binder_length_request': bad})
    assert parse_request_declaration([80, 80]) == {'default': [80, 80]}

def _generator_candidate():
    from trex.schemas import ActionCandidate
    return ActionCandidate(candidate_id='cand-len', parent_result_id=None, method_family='fake_generator', config_delta={}, hypothesis_refs=[])

def _dispatch(tmp_path):
    from trex.archive import Archive
    from trex.controller import _dispatch_candidate_to_gpu
    from trex.schemas import TargetConstraint
    return _dispatch_candidate_to_gpu(_generator_candidate(), gpu_id='0', archive=Archive(tmp_path / 'archive'), target=TargetConstraint('TRIMER_TEST', 'receptor', chain_ids=['A', 'B', 'C']), target_pdb='/tmp/target.pdb', round_id=1, archive_root=tmp_path / 'archive')

def test_campaign_dispatch_without_request_uses_recorded_campaign_length_domain(tmp_path, monkeypatch, fake_generator):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.delenv('TREX_BINDER_LENGTH_REQUEST', raising=False)
    tranches = _qualified_tranches(tmp_path, {'length_domain': {'minimum': 60, 'maximum': 160}})
    with patch('trex.controller._exec_extension_async', return_value=(MagicMock(name='proc'), tmp_path / 'o')) as launch, patch('trex.controller.active_tranches', return_value=tranches):
        assert _dispatch(tmp_path) is not None
    assert tuple(launch.call_args.args[1].length_range) == (80, 150)
    receipt = json.loads(next((tmp_path / 'archive').rglob('trex_length_request.json')).read_text())
    assert receipt['request_source'] == 'd28_search_domain'
    assert receipt['qualified_domain']['range'] == [60, 160]

def _qualified_tranches(tmp_path, receipt_body):
    """Active tranche controller whose generator qualification receipt has ``receipt_body``."""
    from types import SimpleNamespace
    receipt = tmp_path / 'fake_generator_qualification.json'
    receipt.write_text(json.dumps(receipt_body))
    config = {'campaign': {'capabilities': {'fake_generator': {'qualification_receipt': str(receipt)}}}}
    return SimpleNamespace(config=config, guarded_dispatch=lambda cand, launch: launch())

def test_campaign_dispatch_records_requested_length(tmp_path, monkeypatch, fake_generator):
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[80, 80]')
    tranches = _qualified_tranches(tmp_path, {'length_domain': {'minimum': 60, 'maximum': 120}})
    with patch('trex.controller._exec_extension_async', return_value=(MagicMock(name='proc'), tmp_path / 'o')) as launch, patch('trex.controller.active_tranches', return_value=tranches):
        assert _dispatch(tmp_path) is not None
    lengths = launch.call_args.args[1].length_range
    assert tuple(lengths) == (80, 80)
    receipts = list((tmp_path / 'archive').rglob('trex_length_request.json'))
    receipt = json.loads(receipts[0].read_text())
    assert receipt['effective']['range'] == [80, 80] and receipt['profile'] == 'campaign'
    assert receipt['request_source'] == 'campaign_declaration'
    assert receipt['qualified_domain']['range'] == [60, 120]

@pytest.mark.parametrize('receipt_body,status', [({'native_parameters': {'num_samples': {'minimum': 1, 'maximum': 2}}}, 'undeclared_in_receipt'), (None, 'no_qualification_receipt_configured')])
def test_campaign_dispatch_requires_declared_qualified_length_domain(tmp_path, monkeypatch, receipt_body, status, fake_generator):
    """An undeclared qualified layer fails closed under a campaign profile (never widened)."""
    from trex.execution.dispatch import PermanentDispatchSkip
    monkeypatch.setenv('TREX_CAMPAIGN_GOAL_PROFILE', 'structural_campaign')
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[80, 80]')
    tranches = None if receipt_body is None else _qualified_tranches(tmp_path, receipt_body)
    with patch('trex.controller._exec_extension_async') as launch, patch('trex.controller.active_tranches', return_value=tranches):
        with pytest.raises(PermanentDispatchSkip, match=f'length_policy: qualified_length_domain_{status}'):
            _dispatch(tmp_path)
    assert launch.call_count == 0

def test_submission_eligibility_uses_submission_rule_not_campaign_domain(tmp_path, monkeypatch):
    from trex.design_contracts import annotate_submission_eligibility, check_generated_binder
    from trex.output_identity import MAP_KEY
    from trex.schemas import ResultRecord
    monkeypatch.setenv('TREX_BINDER_LENGTH_LIMITS', '50,120')
    check_generated_binder('A' * 130)
    with pytest.raises(ValueError):
        check_generated_binder('A' * 260)
    pdb = tmp_path / 'c.pdb'
    lines = []
    for (chain, n) in (('A', 3), ('B', 130)):
        for i in range(1, n + 1):
            lines.append(f'ATOM  {len(lines) + 1:5d}  CA  ALA {chain}{i:4d}    {i:8.3f}{0:8.3f}{0:8.3f}  1.00 90.00           C\n')
    pdb.write_text(''.join(lines) + 'END\n')
    mapping = {'target_chains': ['A'], 'binder_chain': 'B'}
    record = ResultRecord('r', [], 't', 'rfdiffusion3',  {},   0.0, 'ok', {'output_chain_identity': 'verified'}, {'pdb_path': str(pdb), MAP_KEY: json.dumps(mapping)})
    with patch('trex.output_identity.validate_output_chains', side_effect=lambda m, p: m):
        annotated = annotate_submission_eligibility(record)
    assert annotated.bins['submission_length_eligible'] == 'true'
    assert annotated.bins['campaign_length_domain'] == 'outside'
    assert not hasattr(annotated, "panel_ready")

def test_complexa_registry_alone_is_an_explicit_request(tmp_path, monkeypatch):
    monkeypatch.delenv('TREX_BINDER_LENGTH_REQUEST', raising=False)
    registry = LengthDomain(80, 80, 'complexa_native_registry:TRIMER_SITE_LOWER')
    request = resolve_request('complexa_beam', target_id='TRIMER_SITE_LOWER', complexa_registry=registry, campaign=LengthDomain(10, 250, 'execution.binder_length_limits'))
    assert request.requested == (80, 80)
    assert request.receipt['request_source'] == 'complexa_native_registry'
    with pytest.raises(LengthPolicyError, match='outside_declared_domains'):
        resolve_request('complexa_beam', target_id='TRIMER_SITE_LOWER', complexa_registry=registry, qualified=LengthDomain(90, 120, 'qualification_receipt.length_domain'))

def test_one_sided_candidate_request_is_combined_then_validated(monkeypatch):
    monkeypatch.setenv('TREX_BINDER_LENGTH_REQUEST', '[80, 80]')
    request = resolve_request('bindcraft2', target_id='t', native=LengthDomain(25, 250, 'method.json'), config_delta={'target_length_max': 120})
    assert request.requested == (80, 120) and request.receipt['request_source'] == 'candidate_partial'
    with pytest.raises(LengthPolicyError, match='inverted'):
        resolve_request('bindcraft2', target_id='t', config_delta={'target_length_max': 60})
    with pytest.raises(LengthPolicyError, match='never clipped'):
        resolve_request('bindcraft2', target_id='t', native=BC1_NATIVE, config_delta={'target_length_max': 240})

def test_malformed_qualified_length_declaration_fails_closed():
    with pytest.raises(LengthPolicyError, match='malformed'):
        qualified_domain({'length_domain': {'minimum': 'eighty', 'maximum': 80}})
    with pytest.raises(LengthPolicyError, match='malformed'):
        qualified_domain({'native_parameters': ['target_length_min']})

def test_malformed_complexa_registry_is_unreadable_not_a_crash(tmp_path):
    registry = tmp_path / 'configs/targets/targets_dict.yaml'
    registry.parent.mkdir(parents=True)
    registry.write_text('target_dict_cfg:\n  T: [80, 80]\n')
    assert complexa_registry_domain(tmp_path, 'T') is None
    registry.write_text('- not a mapping\n')
    assert complexa_registry_domain(tmp_path, 'T') is None
