"""Local server start errors, resume identity, call-record reasks and the recorded default allocation."""
from __future__ import annotations
import io
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
import yaml
from trex.llm.local_server import check_endpoint as _real_check_endpoint
from trex.tests.fixtures.decision_rule_profiles_shared_rules import structural_rules
from trex.tests.fixtures.campaign_control import action, built, campaign
from trex.tests.fixtures.tranche_controller import bridge
from trex.tests.fixtures.campaign_entry_prepare_and_approve import prepared_fixture
ROOT = Path(__file__).resolve().parents[2]

def _design(source, *, provenance=None):
    """``trex design`` (which forwards to ``trex.campaign.cli._run``); preflight, provenance and the
    controller are stubbed, the local server and the exit-code mapping are real."""
    from trex.campaign.preflight import PreflightReport
    from trex.campaign.provenance import CampaignProvenanceArtifact
    from trex.cli import main
    artifact = CampaignProvenanceArtifact(path=source.parent / 'provenance.json', source_tree_sha256='s', model_content_sha256=None)
    controller = Mock(return_value=0)
    with patch('trex.campaign.cli.preflight_campaign', return_value=PreflightReport(())), patch('trex.campaign.cli.write_campaign_provenance', side_effect=provenance, return_value=artifact), patch('trex.controller.main', controller):
        return (main(['design', str(source)]), controller)

def _free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]

def _qwen_campaign(tmp_path, port, *, startup_timeout_s=1500.0, simple_controller=None):
    """A campaign whose local Qwen server (llm.server) this run starts on ``port``."""
    from trex.tests.fixtures.campaign_interface import _campaign_file
    source = _campaign_file(tmp_path, simple_controller=simple_controller, extra={'llm': {'profile': 'qwen_v1', 'model': 'vllm/Qwen/Qwen3.6-27B-FP8', 'base_url': f'http://127.0.0.1:{port}/v1', 'server': {'python': 'serving/bin/python', 'model_path': 'weights', 'model_manifest': 'manifest.json', 'gpu': 0, 'startup_timeout_s': startup_timeout_s}}})
    raw = yaml.safe_load(source.read_text())
    raw['run']['llm_gpu'] = 0
    source.write_text(yaml.safe_dump(raw))
    return source

def _serving_files(tmp_path):
    (tmp_path / 'serving/bin').mkdir(parents=True)
    (tmp_path / 'serving/bin/python').touch()
    (tmp_path / 'weights').mkdir()

@pytest.fixture
def server(monkeypatch):
    """The vLLM process and its readiness probe are fakes; everything else is the real start path."""
    from trex.llm import local_server
    for key in ('TREX_ALLOCATION_DEADLINE_EPOCH', 'SLURM_JOB_END_TIME', 'CUDA_VISIBLE_DEVICES'):
        monkeypatch.delenv(key, raising=False)
    (started, original) = ([], local_server.subprocess.Popen)
    proc = SimpleNamespace(pid=1, returncode=None)
    proc.poll = lambda : proc.returncode

    def popen(command, **kwargs):
        if 'vllm.entrypoints.openai.api_server' not in command:
            return original(command, **kwargs)
        started.append(command)
        return proc
    monkeypatch.setattr(local_server.subprocess, 'Popen', popen)
    monkeypatch.setattr(local_server, 'check_endpoint', lambda *a, **k: None)
    monkeypatch.setattr('trex.backends.process_management.terminate_process_group', lambda p: None)
    return SimpleNamespace(module=local_server, started=started, proc=proc)

def test_server_configuration_errors_are_typed(tmp_path, monkeypatch):
    from trex.llm import local_server
    with pytest.raises(local_server.LocalServerConfigurationError, match='unknown keys'):
        local_server.validate_server_config({'python': 'p'}, base_dir=tmp_path, worker_gpus=['1'])
    with pytest.raises(local_server.LocalServerConfigurationError, match="mtp must be true or false"):
        local_server.validate_server_config(
            dict(python="p", model_path="m", model_manifest="f", gpu="0", mtp="false"),
            base_dir=tmp_path, worker_gpus=["1"])
    monkeypatch.setattr(local_server, 'build_opener', lambda *a: SimpleNamespace(open=lambda url, timeout: io.BytesIO(json.dumps({'data': [{'id': 'Other-7B'}]}).encode())))
    with pytest.raises(local_server.LocalServerConfigurationError, match='does not serve the configured model'):
        local_server.check_endpoint('http://127.0.0.1:12999/v1', 'Qwen3.6-27B-FP8')
    assert issubclass(local_server.LocalServerConfigurationError, ValueError)

@pytest.mark.parametrize('case', ['invalid_server', 'missing_python', 'missing_model_path', 'model_not_served'])
def test_configuration_errors_before_the_start_attempt_exit_4(tmp_path, bridge, server, monkeypatch, capsys, case):
    port = _free_port()
    source = _qwen_campaign(tmp_path, port, simple_controller=bridge)
    provenance = None
    if case == 'invalid_server':
        raw = yaml.safe_load(source.read_text())
        raw['llm']['server']['unknown_key'] = 1
        source.write_text(yaml.safe_dump(raw))
    else:
        _serving_files(tmp_path)
    if case == 'missing_python':
        (tmp_path / 'serving/bin/python').unlink()
    elif case == 'missing_model_path':
        (tmp_path / 'weights').rmdir()
    elif case == 'model_not_served':
        monkeypatch.setattr(server.module, 'build_opener', lambda *a: SimpleNamespace(open=lambda url, timeout: io.BytesIO(json.dumps({'data': [{'id': 'Other-7B'}]}).encode())))
        provenance = lambda *a: _real_check_endpoint(f'http://127.0.0.1:{port}/v1', 'Qwen3.6-27B-FP8')
    holder = socket.socket()
    if case in {'missing_python', 'missing_model_path'}:
        holder.bind(('127.0.0.1', port))
        holder.listen()
    try:
        (code, controller) = _design(source, provenance=provenance)
    finally:
        holder.close()
    assert code == 4 and (not controller.called)
    assert len(server.started) == (case == 'model_not_served')
    message = {'invalid_server': 'llm.server requires', 'missing_python': 'python not found', 'missing_model_path': 'model_path not found', 'model_not_served': 'does not serve the configured model'}[case]
    assert message in capsys.readouterr().err

@pytest.mark.parametrize('case, code', [('port_in_use', 2), ('no_allocation_time', 2), ('startup_deadline', 2), ('exited_during_startup', 1)])
def test_start_failures_keep_the_bounded_restart_path(tmp_path, bridge, server, monkeypatch, case, code):
    port = _free_port()
    source = _qwen_campaign(tmp_path, port, simple_controller=bridge, startup_timeout_s=1.0 if case == 'startup_deadline' else 1500.0)
    _serving_files(tmp_path)
    holder = socket.socket()
    if case == 'port_in_use':
        holder.bind(('127.0.0.1', port))
        holder.listen()
    elif case == 'no_allocation_time':
        monkeypatch.setenv('TREX_ALLOCATION_DEADLINE_EPOCH', '1')
    elif case == 'startup_deadline':
        monkeypatch.setattr(server.module, 'check_endpoint', Mock(side_effect=ConnectionRefusedError()))
    else:
        server.proc.returncode = 1
    try:
        if code == 1:
            with pytest.raises(RuntimeError, match='exited during startup'):
                _design(source)
        else:
            (result, controller) = _design(source)
            assert result == code and (not controller.called)
    finally:
        holder.close()

def _recorded(archive_root, *, seed, digest, schema='retired_run_provenance_v3'):
    archive_root.mkdir(parents=True)
    payload = {'schema_version': schema, 'controller': {'seed': seed}}
    if digest is not None:
        payload['source'] = {'tree_sha256': digest, 'n_files': 1}
    (archive_root / 'run_provenance.json').write_text(json.dumps(payload))

@pytest.mark.parametrize('case, code', [('fresh', 0), ('crash_restart', 0), ('seed_changed', 4), ('source_changed', 4), ('no_recorded_digest', 0)])
def test_resume_refuses_another_seed_or_source_tree(tmp_path, bridge, capsys, case, code):
    from trex.provenance import source_tree_digest
    from trex.tests.fixtures.campaign_interface import _campaign_file
    source = _campaign_file(tmp_path, simple_controller=bridge)
    archive = tmp_path / 'runs/campaign-a'
    if case != 'fresh':
        _recorded(archive, seed=8 if case == 'seed_changed' else 7, digest={'source_changed': '0' * 64, 'no_recorded_digest': None}.get(case, source_tree_digest(ROOT)[0]), schema='retired_run_provenance_v1' if case == 'no_recorded_digest' else 'retired_run_provenance_v3')
    (result, controller) = _design(source)
    err = capsys.readouterr().err
    assert result == code and controller.called == (code == 0)
    if code == 4:
        assert sorted((p.name for p in archive.iterdir())) == ['run_provenance.json']
        assert {'seed_changed': 'Campaign seed changed on resume', 'source_changed': 'T-REX source tree changed on resume'}[case] in err
    assert ('source check skipped' in err) == (case == 'no_recorded_digest')

@pytest.mark.parametrize('role', ['planner', 'supervisor'])
def test_call_records_carry_the_attempt_and_the_report_counts_reasks(campaign, monkeypatch, structural_rules, role):
    from trex import live_tick
    from trex.reporting.view import build_view, render
    from trex.schemas import CandidateDecision, LLMCallRecord, PlannerOutput, SupervisorOutput
    (adapter, _) = campaign
    calls = {'planner': 0, 'supervisor': 0}

    def planner(evidence, **kwargs):
        calls['planner'] += 1
        if role == 'planner' and calls['planner'] == 1:
            return PlannerOutput(False, False,  'parse_fail', [], '', '{"cards": [', {'resolved_model_status': 'verified'})
        (hypothesis, _) = built(evidence)
        return PlannerOutput(True, False,  None, [hypothesis], 'fixture', '{}', {'resolved_model_status': 'verified'})

    def supervisor(evidence, hypotheses, candidates, **kwargs):
        calls['supervisor'] += 1
        if role == 'supervisor' and calls['supervisor'] == 1:
            return SupervisorOutput(False, False,  'parse_fail', {}, [], '', '{"cards": [', {'resolved_model_status': 'verified'})
        candidate = candidates[0]
        decision = CandidateDecision(candidate_id=candidate.candidate_id, mode='explore', evidence_refs=['evidence'], global_rank=1, reasoning_trace='reduce uncertainty')
        return SupervisorOutput(True, False,  None, {'explore': 1.0, 'exploit': 0.0, 'rescue': 0.0}, [decision], 'fixture', '{}', {'resolved_model_status': 'verified'}, [action(evidence, candidate)])
    monkeypatch.setattr(live_tick, 'call_planner', planner)
    monkeypatch.setattr(live_tick, 'call_supervisor', supervisor)
    live_tick.run_live_tick(adapter.archive, adapter.target, tick_id='tick019', tick_id_int=19, elapsed_wall_h=0.01, remaining_wall_h=1, available_slots_override=1)
    recorded = {r: [c.provider_usage.get('rejection_reinvocation') for c in adapter.archive.iter_records(LLMCallRecord) if c.role == r] for r in ('planner', 'supervisor')}
    other = 'supervisor' if role == 'planner' else 'planner'
    assert recorded == {role: [0, 1], other: [0]}
    view = build_view(adapter.archive.root)
    accounting = view['decision_call_accounting']
    assert accounting['by_role'][role]['re_asks'] == 1 and accounting['by_role'][other]['re_asks'] == 0
    assert accounting['totals']['re_asks'] == 1 and accounting['totals']['attempt_not_recorded'] == 0
    assert 'Re-asks, in-call repairs, re-decisions and lookups (counted separately)' in render(view)

def test_report_counts_reasks_repairs_and_lookups_separately():
    from trex.reporting.decisions import call_accounting
    calls = [{'role': 'planner', 'provider_usage': {'rejection_reinvocation': 0, 'context_calls': [{'lookup_kind': 'needs_context_refs'}, {}]}}, {'role': 'planner', 'provider_usage': {'rejection_reinvocation': 1, 'context_calls': [{}]}}, {'role': 'supervisor', 'provider_usage': {'rejection_reinvocation': 0, 'schema_repair': {'status': 'accepted'}, 'context_calls': [{'lookup_kind': 'needs_context_pages', 'lookup_refused': {'code': 'x'}}, {'lookup_kind': 'needs_context_refs'}, {}]}}, {'role': 'critic', 'provider_usage': {}}]
    result = call_accounting(calls)
    assert result['totals'] == {'calls': 4, 're_asks': 1, 'in_call_repairs': 1, 're_decisions': 0, 'lookups': 3, 'attempt_not_recorded': 1}
    assert result['by_role']['planner'] == {'calls': 2, 're_asks': 1, 'in_call_repairs': 0, 're_decisions': 0, 'lookups': 1, 'attempt_not_recorded': 0}
    assert result['by_role']['supervisor'] == {'calls': 1, 're_asks': 0, 'in_call_repairs': 1, 're_decisions': 0, 'lookups': 2, 'attempt_not_recorded': 0}

@pytest.fixture(params=['su_per_worker_gpu_hour'])
def definition(request, tmp_path):
    from trex.tests.fixtures.campaign_definition_resolution import changed
    return changed(tmp_path)

def test_prepare_records_the_default_allocation_only_when_it_applies(prepared_fixture, definition, request):
    from trex import campaign_entry as ce
    from trex.campaign_objective import allocation
    from trex.campaign_objective import _allocation_goal
    default_goal = _allocation_goal({"objectives": {}})
    from trex.target_context import load_context
    applies = request.node.callspec.params['definition'] == 'no_allocation'
    assert (allocation(load_context(definition.context_path)[0]) is None) == applies
    (run_prepare, _, _) = prepared_fixture
    if applies:
        (code, run) = run_prepare('default_allocation')
    else:
        (code, run) = run_prepare('typed_allocation', extra={'campaign': definition.template['template_id']}, **{'--config': str(definition.yaml_path), '--worker-gpus': None, '--max-wall-h': None, '--worker-budget-gpu-h': None, '--seed': None})
    assert code == 3
    manifest = json.loads((run / ce.FILES['manifest']).read_text())
    report = json.loads((run / ce.FILES['report']).read_text())
    expected = {'reason': 'target context sets no objectives.allocation', 'campaign_goal': default_goal}
    assert manifest['configuration_resolution'].get('allocation_default_applied') == (expected if applies else None)
    assert report.get('allocation_default_applied') == (expected if applies else None)
    assert default_goal['secondary_goals'] == []
