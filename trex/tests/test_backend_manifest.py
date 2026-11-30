"""Exercise declarative plugins through the existing registry and archive boundary."""
import importlib
import json
from dataclasses import replace
from pathlib import Path
import sys

import pytest

from trex.backend_manifest import adapter_from_manifest, load_manifest
from trex.backend_extensions import BackendCommand, BackendLaunchContext, clear_backend_adapter_cache
from trex.capability_registry import default_registry
from trex.output_parsers import ParserContext
from trex.schemas import TargetConstraint
from trex.scaffold import main
from trex.tests.fixtures.evidence_methods import candidate, pdb_file, record


@pytest.fixture
def definition(tmp_path):
    root = tmp_path/'plugin'
    assert main(['init','--family','demo_method','--executable','native-tool',
                 '--out-dir',str(root),'--declarative']) == 0
    return root/'method.json'


from trex.tests.fixtures.backend_manifest import hooks, context  # noqa: F401


def test_declarative_scaffold_is_registered_but_explicitly_unqualified(definition, monkeypatch):
    monkeypatch.syspath_prepend(str(definition.parent))
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS','1')
    monkeypatch.setenv('TREX_BACKEND_PLUGINS','trex_demo_method_backend:ADAPTER')
    clear_backend_adapter_cache()
    try:
        cap=default_registry().get('demo_method')
        assert cap.role=='generator' and cap.outputs_diagnostic_only
        assert cap.allowed_params=={'num_designs':(1,4)}
        assert cap.integer_params==frozenset({'num_designs'})
        assert cap.preflight()[0] is False
    finally:
        clear_backend_adapter_cache()
        sys.modules.pop('trex_demo_method_backend',None)


def test_new_exact_generator_uses_the_shared_candidate_and_dispatch_contract(definition, monkeypatch):
    from trex.campaign_contract import native_parameters
    from trex.length_policy import (dispatch_request, exact_length_proposal_rule, launch_config_delta,
                                    materialize_exact_length, request_mode)
    from trex.methods.registry import MethodRegistry

    manifest = json.loads(definition.read_text())
    manifest.update(requires_exact_binder_length=True, length_range=[40, 120])
    definition.write_text(json.dumps(manifest))
    monkeypatch.syspath_prepend(str(definition.parent))
    monkeypatch.setenv("TREX_DISABLE_ENTRYPOINT_BACKENDS", "1")
    monkeypatch.setenv("TREX_BACKEND_PLUGINS", "trex_demo_method_backend:ADAPTER")
    monkeypatch.setenv("TREX_BINDER_LENGTH_REQUEST", "[65,85]")
    monkeypatch.setenv("TREX_BINDER_LENGTH_LIMITS", "50,100")
    clear_backend_adapter_cache()
    try:
        family = "demo_method"
        assert request_mode(family) == "exact"
        domain = MethodRegistry.discover().get(family).parameters.native_api["binder_length"]
        assert (domain.low, domain.high, domain.integer) == (40, 120, True)
        param = {"minimum": 60, "maximum": 80, "type": "integer"}
        contract = {"length_domain": param, "native_parameters": {}}
        config = {"require_qualification": False, "campaign": {"capabilities": {
            family: {"execution_contract": contract}}}}
        rule = exact_length_proposal_rule(family, config, "toy", {}, None)
        for proposal in ({}, {"binder_length": [72, 92]}, {"binder_length": 73}):
            delta = materialize_exact_length(proposal, rule, seed=7, proposal_key=["H1", proposal])
            cap = {"native_parameters": {"binder_length": rule}}
            cand = replace(candidate(family), config_delta=native_parameters(cap, delta, family))
            length = cand.config_delta["binder_length"]
            assert (72 if isinstance(proposal.get("binder_length"), list) else 65) <= length <= 80
            if proposal.get("binder_length") == 73:
                assert length == 73
            request = dispatch_request(cand, target_id="toy", table={}, tranche_config=config)
            assert request.requested == (length, length)
            assert launch_config_delta(cand.config_delta, request) == {}
    finally:
        clear_backend_adapter_cache()
        sys.modules.pop("trex_demo_method_backend", None)


def test_defaults_input_integrity_provenance_and_idempotent_parse(definition,tmp_path):
    adapter=adapter_from_manifest(definition,**hooks());ctx=context(tmp_path)
    original=ctx.target_pdb.read_bytes()
    launch=adapter.build_command(ctx)
    assert ctx.candidate.config_delta=={} and ctx.target_pdb.read_bytes()==original
    snapshot=json.loads((launch.output_dir/'trex_method_manifest.json').read_text())
    assert snapshot['requested_config']=={} and snapshot['effective_config']=={'num_designs':1}
    parser=ParserContext('toy','rb',ctx.candidate.candidate_id,[ctx.candidate.candidate_id],'demo_method')
    first=adapter.parse_output(launch.output_dir,parser)
    assert first==adapter.parse_output(launch.output_dir,parser)
    assert first[0].gpu_h==0 and 'method_manifest_sha256' in first[0].artifacts
    with pytest.raises(ValueError,match='different manifest'):
        adapter.parse_output(launch.output_dir,replace(parser,target_id='different'))


@pytest.mark.parametrize('delta',[{'num_designs':0},{'num_designs':1.5},{'num_designs':True},{'invented':1}])
def test_invalid_settings_fail_before_native_input_writes(definition,tmp_path,delta):
    adapter=adapter_from_manifest(definition,**hooks());ctx=context(tmp_path)
    with pytest.raises(ValueError,match='settings'):
        adapter.build_command(replace(ctx,candidate=replace(ctx.candidate,config_delta=delta)))
    assert not ctx.output_root.exists()


def test_changed_manifest_and_bad_target_fail_closed(definition,tmp_path):
    adapter=adapter_from_manifest(definition,**hooks());ctx=context(tmp_path)
    with pytest.raises(ValueError,match='target/hotspot'):
        adapter.build_command(replace(ctx,target=replace(ctx.target,hotspots=[])))
    d=json.loads(definition.read_text());d['parameters']['num_designs']['max']=8
    definition.write_text(json.dumps(d))
    assert adapter.capability.preflight()[0] is False
    with pytest.raises(ValueError,match='changed'):
        adapter.build_command(ctx)


def test_native_canonical_metric_leak_is_rejected(definition,tmp_path):
    h=hooks();original=h['parse_output']
    h['parse_output']=lambda *args: [replace(original(*args)[0],metrics={'pLDDT':99.})]
    adapter=adapter_from_manifest(definition,**h);ctx=context(tmp_path);launch=adapter.build_command(ctx)
    parser=ParserContext('toy','rb',ctx.candidate.candidate_id,[ctx.candidate.candidate_id],'demo_method')
    with pytest.raises(ValueError,match='canonical strict'):
        adapter.parse_output(launch.output_dir,parser)


@pytest.mark.parametrize('invalid_result', [False, True, {'valid': True}])
def test_target_hook_must_raise_or_return_none(definition, tmp_path, invalid_result):
    native = hooks()
    native['validate_target'] = lambda *_: invalid_result
    adapter = adapter_from_manifest(definition, **native)
    ctx = context(tmp_path)
    with pytest.raises(ValueError, match='return None on success or raise'):
        adapter.build_command(ctx)
    assert not ctx.output_root.exists()
