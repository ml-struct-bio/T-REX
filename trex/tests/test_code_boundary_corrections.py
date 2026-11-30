"""Startup, transport and worker boundary regressions.

No native predictors, provider calls, GPU, scientific policy or active-run writes.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import yaml

from trex import campaign_entry as ce
from trex.campaign.config import ConfigError, parse_campaign
from trex.execution.provider_budget import ProviderBudget
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa:F401
from trex.tests.fixtures.live_campaign_view import archive  # noqa:F401
from trex.tests.fixtures.claude_cli_client import client, metadata  # noqa:F401
from trex.tests.fixtures.campaign_entry_prepare_and_approve import definition, prepared_fixture  # noqa:F401


def mutate(path, change):
    value = yaml.safe_load(path.read_text())
    change(value)
    path.write_text(yaml.safe_dump(value))


def budget(tmp_path, monkeypatch):
    b = ProviderBudget(tmp_path)
    b.initialize(dict(max_attempts=2, max_output_tokens_per_call=4096, max_prompt_bytes=100000))
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    return b


def test_production_duration_cannot_silently_default(target_campaign):
    path = target_campaign()
    mutate(path, lambda d: d['run'].pop('max_wall_hours'))
    with pytest.raises(ConfigError, match='max_wall_hours explicitly'):
        parse_campaign(path)


def test_worker_denominator_cannot_exclude_serving_twice(target_campaign):
    path = target_campaign()
    def change(d):
        d['run'].update(llm_gpu='3', worker_gpus=['0', '1', '2'], charged_worker_gpus=2)
    mutate(path, change)
    with pytest.raises(ConfigError, match='must equal'):
        parse_campaign(path)


def test_null_timeout_is_typed_configuration_error(target_campaign):
    path = target_campaign()
    mutate(path, lambda d: d['execution'].update(adaptive_timeout=None))
    with pytest.raises(ConfigError, match='adaptive_timeout must be a mapping'):
        parse_campaign(path)


def test_relative_template_belongs_to_yaml_directory(target_campaign, monkeypatch):
    path = target_campaign()
    original = parse_campaign(path).execution.tranche_config_path
    local = path.parent / 'local.template.json'
    local.write_bytes(Path(original).read_bytes())
    mutate(path, lambda d: d['execution'].update(tranche_config_path=local.name))
    monkeypatch.chdir(path.parent.parent)
    assert parse_campaign(path).execution.tranche_config_path == str(local)


def test_prepared_model_needs_named_profile(target_campaign):
    path = target_campaign()
    def change(d):
        d['llm'] = {'model': 'claude-cli/claude-opus-5', 'effort': 'medium'}
    mutate(path, change)
    with pytest.raises(ce.PrepareError, match='llm.profile'):
        ce.load_definition(path)


def test_hotspot_reset_emitted_even_when_unspecified():
    from trex.campaign.execution_policy import ExecutionConfig
    assert ExecutionConfig().environment()['TREX_SEQUENCE_ONLY_HOTSPOTS'] == ''


def test_same_visible_prompt_budget_does_not_count_json_escape_overhead(tmp_path, monkeypatch):
    from trex.llm.openai_client import OpenAIClient
    visible = 'context\n{"quoted": "facts"}'
    b = ProviderBudget(tmp_path)
    b.initialize(dict(max_attempts=1, max_output_tokens_per_call=100, max_prompt_bytes=len(visible.encode())))
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(tmp_path))
    c = OpenAIClient(model='local-model', base_url='http://127.0.0.1:8000/v1', api_key='local')
    c.client.chat.completions.create = Mock(return_value=NS(model='local-model', usage=None,
        choices=[NS(message=NS(content='{}', tool_calls=[]), finish_reason='stop')]))
    c.chat([{'role': 'user', 'content': '{"quoted": "facts"}'}], system='context', max_tokens=100)
    entry, = json.loads(b.path.read_text())['attempts'].values()
    assert entry['prompt_bytes'] == len(visible.encode())


@pytest.mark.parametrize('generic', [False, True])
def test_canonical_protocol_registers_alternate_pose_af2_worker(generic):
    from trex.observations.protocols import EXECUTION_ADAPTERS
    pid = 'canonical_af2_binder_aligned' if generic else 'canonical_af2_target_aligned'
    template = {'observations': {pid: {'kind': 'af2_refold'}}}
    if generic:
        template['resolved_parts'] = {}
    d = NS(methods={}, template=template)
    env = ce.plugin_environment(d, {}, {pid: {'status': 'configured'}}, ce.REPO_ROOT)
    assert EXECUTION_ADAPTERS['observation_af2'] in env['TREX_BACKEND_PLUGINS'].split(',')


def test_canonical_prepared_adapter_loads_real_advisory_worker(monkeypatch):
    from trex.backend_extensions import clear_backend_adapter_cache, get_backend_adapter
    from trex.observations.backends import build_af2
    d = NS(methods={}, template={'observations': {'canonical_af2_binder_aligned': {'kind': 'af2_refold'}}})
    env = ce.plugin_environment(d, {}, {'canonical_af2_binder_aligned': {'status': 'configured'}}, ce.REPO_ROOT)
    monkeypatch.setenv('TREX_BACKEND_PLUGINS', env['TREX_BACKEND_PLUGINS'])
    monkeypatch.setenv('TREX_DISABLE_ENTRYPOINT_BACKENDS', '1')
    clear_backend_adapter_cache()
    try:
        adapter = get_backend_adapter('observation_af2')
        assert adapter is not None and adapter.build_command is build_af2
        assert adapter.capability.outputs_diagnostic_only
    finally:
        clear_backend_adapter_cache()


def test_batch_prelude_scrubs_policy_and_retains_auth(tmp_path):
    lines = ce._run_environment_lines(tmp_path, sys.executable)
    # The policy scrub is the part of the prelude before its PS1 line.
    prefix = lines[:lines.index('export PS1="${PS1:-}"')]
    command = '\n'.join(prefix + ['env -0'])
    env = dict(os.environ, TREX_METHOD_SEARCH_PROFILE='core_method_search',
               TREX_SEQUENCE_ONLY_HOTSPOTS='Z999', TREX_CLAUDE_TOKEN_FILE='/private/token-file')
    result = subprocess.run(['bash', '-c', command], env=env, capture_output=True, check=True)
    observed = dict(row.split(b'=', 1) for row in result.stdout.split(b'\0') if b'=' in row)
    assert b'TREX_METHOD_SEARCH_PROFILE' not in observed
    assert b'TREX_SEQUENCE_ONLY_HOTSPOTS' not in observed
    assert observed[b'TREX_CLAUDE_TOKEN_FILE'] == b'/private/token-file'


@pytest.mark.parametrize('name,value', [
    ('TREX_METHOD_SEARCH_PROFILE', 'core_method_search'),
    ('TREX_CHAIN_REFILTER_MAX_PER_TICK', '99'),
    ('TREX_HIGH_COST_MAX_PARALLEL', '99'),
    ('TREX_SEQUENCE_ONLY_HOTSPOTS', 'Z999'),
])
def test_installation_cannot_inject_run_policy(prepared_fixture, tmp_path, name, value):
    run_prepare, _, _ = prepared_fixture
    profile = tmp_path / 'policy.env'
    profile.write_text(f'TMPDIR=/tmp\n{name}={value}\n')
    with pytest.raises(ce.PrepareError, match='run-owned variables'):
        run_prepare('bad_policy', **{'--installation-profile': str(profile)})
    assert not (tmp_path / 'runs/bad_policy').exists()


def test_cli_interrupt_finishes_attempt_as_unknown(tmp_path, monkeypatch, client):
    b = budget(tmp_path, monkeypatch)
    def interrupted(*args):
        raise KeyboardInterrupt('operator interrupt')
    monkeypatch.setattr(client, '_run', interrupted)
    with pytest.raises(KeyboardInterrupt):
        client.chat([{'role': 'user', 'content': 'facts'}], max_tokens=100)
    attempt, = json.loads(b.path.read_text())['attempts'].values()
    assert attempt['status'] == 'incomplete'
    assert attempt['usage'] is None and 'operator interrupt' in attempt['failure']


@pytest.mark.parametrize('native_usage', [True, False])
def test_openai_compatible_actual_attempts_use_common_ledger(tmp_path, monkeypatch, native_usage):
    from trex.llm.openai_client import OpenAIClient
    b = budget(tmp_path, monkeypatch)
    c = OpenAIClient(model='local-model', base_url='http://127.0.0.1:8000/v1', api_key='local', max_retries=1)
    response = NS(model='local-model', usage=NS(prompt_tokens=10, completion_tokens=3) if native_usage else None,
                  choices=[NS(message=NS(content='{}', tool_calls=[]), finish_reason='stop')])
    class APIConnectionError(Exception):
        pass
    c.client.chat.completions.create = Mock(side_effect=[APIConnectionError('offline'), response])
    out = c.chat([{'role': 'user', 'content': 'facts'}], max_tokens=100)
    attempts = sorted(json.loads(b.path.read_text())['attempts'].values(), key=lambda a: a['created_at'])
    assert len(attempts) == 2 and b.exhausted()
    assert attempts[0]['status'] == 'incomplete' and attempts[0]['usage'] is None
    assert attempts[1]['status'] == 'complete'
    assert attempts[1]['usage']['input_tokens'] == (10 if native_usage else None)
    assert attempts[1]['usage']['cost_usd'] is None
    assert out.usage['attempt_count'] == 2
    with pytest.raises(ValueError, match='ceiling'):
        c.chat([{'role': 'user', 'content': 'facts'}], max_tokens=100)
    assert c.client.chat.completions.create.call_count == 2


def test_report_survives_corrupt_line_but_labels_partial(archive, tmp_path):
    from trex.reporting.view import write_view
    with (archive / 'llm_call_records.jsonl').open('a') as f:
        f.write('{"broken":')
    result = write_view(archive, tmp_path / 'report')
    assert result['data_completeness'] == 'partial'
    assert result['parse_errors'] and result['exact_calls']
    assert 'PARTIAL ARCHIVE' in (tmp_path / 'report/index.html').read_text()


def test_usage_summary_distinguishes_unknown_from_real_zero(archive):
    from trex.analysis import campaign_summary
    (archive / 'llm_call_records.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in (
        {'role': 'planner', 'tokens_in': 10, 'tokens_out': 3},
        {'role': 'planner', 'tokens_in': 0, 'tokens_out': 0},
        {'role': 'planner', 'tokens_in': None, 'tokens_out': None})))
    summary = campaign_summary(archive)['llm_usage']
    result = summary['by_role']['planner']
    assert result['tokens_in'] == 10 and result['tokens_out'] == 3
    assert result['unknown_input_token_calls'] == result['unknown_output_token_calls'] == 1
    assert summary['unknown_input_token_calls'] == summary['unknown_output_token_calls'] == 1


def test_report_exposes_stop_and_error_evidence(archive):
    from trex.reporting.view import build_view
    (archive / 'llm_auth_stop_123.json').write_text('{"reason":"expired"}')
    (archive / 'controller_errors.jsonl').write_text('{"phase":"live_tick","traceback":"example"}\n')
    result = build_view(archive)
    assert {e['file'] for e in result['operational_health']['events']} == {
        'llm_auth_stop_123.json', 'controller_errors.jsonl'}


def test_controller_error_is_durable_and_redacted(tmp_path, monkeypatch):
    from trex.archive import Archive
    a = Archive(tmp_path / 'archive')
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', 'test-sensitive-value')
    try:
        raise RuntimeError('unavailable test-sensitive-value')
    except RuntimeError as exc:
        a.record_controller_error(tick_id='middle', phase='live_tick', error=exc)
    text = (a.root / 'controller_errors.jsonl').read_text()
    assert 'test-sensitive-value' not in text
    row = json.loads(text)
    assert row['tick_id'] == 'middle' and 'RuntimeError' in row['traceback']


def test_draft_status_exception_does_not_skip_configuration_bindings(tmp_path):
    from trex.campaign.preflight import _tranche_config_check
    from trex.identity import digest
    activation = tmp_path / 'activation.json'
    activation.write_text('{"status":"draft"}')
    config = tmp_path / 'controller.json'
    value = {'schema': 'trex.tranche-controller', 'mode': 'campaign_production',
             'evaluation_tranche_size': 8, 'automatic_observation': None,
             'production_activation': ce._ref(activation)}
    config.write_text(json.dumps(value))
    assert _tranche_config_check(str(config), 8, allow_draft_activation=True).status == 'ok'
    assert _tranche_config_check(str(config), 8).status == 'fail'
    assert _tranche_config_check(str(config), 16, allow_draft_activation=True).status == 'fail'
    assert _tranche_config_check(str(config), 8, {'changed': True}, allow_draft_activation=True).status == 'fail'


@pytest.mark.parametrize('stage', ['draft', 'approved', 'launch'])
def test_required_preflight_failure_prevents_resolution_and_approval(target_campaign, tmp_path, monkeypatch, stage):
    from trex.campaign.config import load_campaign
    from trex.campaign.preflight import PreflightReport
    from trex.validation import Check
    from trex.execution import production
    from trex.methods import resolve as methods_resolve
    campaign = load_campaign(target_campaign())
    run = tmp_path / 'run'; run.mkdir()
    config = {'target_profile': {}, 'evaluator_profile': {}, 'mode': 'adaptive_qualification'}
    (run / ce.FILES['controller_config_draft' if stage == 'draft' else 'controller_config']).write_text(json.dumps(config))
    monkeypatch.setattr(ce, '_campaign_env', lambda root: (campaign, {}))
    monkeypatch.setattr(production, 'activation_report', lambda *a, **k: {
        'activation': {'launch': {'enabled_families': sorted(campaign.effective_families)}}})
    monkeypatch.setattr(methods_resolve, 'resolve', lambda *a, **k: NS(core_methods=lambda: []))
    monkeypatch.setattr(methods_resolve.CampaignMethods, 'from_tranche_config', lambda *a, **k: NS())
    monkeypatch.setattr('trex.campaign.preflight.preflight_campaign', lambda *a, **k: PreflightReport((
        Check('Complexa native target', 'ok', 'synthetic fixture'),
        Check('sequence-tranche controller config', 'fail', 'frozen tranche mismatch'),)))
    with pytest.raises(ValueError, match='Required campaign preflight failed.*frozen tranche mismatch'):
        ce._verify_configuration(run, {}, stage=stage)
    assert not (run / ce.FILES['resolved_methods']).exists()


@pytest.mark.parametrize('error_type', [ConfigError, ValueError, FileNotFoundError])
def test_permanent_preflight_failure_uses_nonrestartable_exit(tmp_path, monkeypatch, error_type):
    from trex.cli import main
    from trex.campaign import cli
    from trex.campaign.config import ConfigError
    def invalid(*args):
        raise error_type('deterministic input mismatch')
    monkeypatch.setattr(cli, 'load_campaign', invalid)
    assert main(['design', str(tmp_path / 'campaign.yaml')]) == 4
    from trex.tests.fixtures.campaign_entry_lifecycle import _restart_script
    completed, calls, log = _restart_script(tmp_path, '4')
    assert completed.returncode == 4
    assert sum('trex.cli design' in c for c in calls) == 1
    assert 'not a crash code' in log


def test_prepared_executables_cannot_change_with_path(target_campaign, tmp_path, monkeypatch):
    d = ce.load_definition(target_campaign())
    run = tmp_path / 'run'; run.mkdir()
    first = tmp_path / 'first'; first.mkdir()
    second = tmp_path / 'second'; second.mkdir()
    for directory in (first, second):
        for name in ('foldseek', 'mmseqs', 'claude'):
            p = directory / name; p.write_text('#!/bin/sh\nexit 0\n'); p.chmod(0o755)
    paths = ce.bind_runtime_executables(d, run, {'PATH': str(first)})
    assert set(paths) == {'foldseek_binary', 'mmseqs_binary', 'claude_binary'}
    monkeypatch.setenv('PATH', str(second))
    ce.check_runtime_executables(run, required=True)
    assert all(str(first) in value for value in paths.values())
    (first / 'foldseek').write_text('#!/bin/sh\nexit 1\n')
    with pytest.raises(ValueError, match='executable changed'):
        ce.check_runtime_executables(run, required=True)


def test_missing_executable_can_be_inspected_but_not_approved(target_campaign, tmp_path):
    d = ce.load_definition(target_campaign())
    run = tmp_path / 'run'; run.mkdir()
    ce.bind_runtime_executables(d, run, {'PATH': str(tmp_path / 'empty')})
    ce.check_runtime_executables(run, required=False)
    with pytest.raises(ValueError, match='unavailable at prepare'):
        ce.check_runtime_executables(run, required=True)


def test_group_termination_kills_child_after_leader_exits(tmp_path, monkeypatch):
    from trex.backends import process_management as pm
    monkeypatch.setattr(pm, 'SIGTERM_GRACE_S', .2)
    child_file = tmp_path / 'child'
    child_code = 'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print("ready",flush=True); time.sleep(60)'
    leader_code = ('import subprocess,sys,time; from pathlib import Path; '
                   'p=subprocess.Popen([sys.executable,"-u","-c",sys.argv[1]],stdout=subprocess.PIPE); '
                   'p.stdout.readline(); marker=Path(sys.argv[2]); pending=marker.with_suffix(".tmp"); '
                   'pending.write_text(str(p.pid)); pending.replace(marker); time.sleep(60)')
    leader = subprocess.Popen([sys.executable, '-c', leader_code, child_code, str(child_file)], start_new_session=True)
    child_pid = None
    try:
        import time
        until = time.monotonic() + 5
        while not child_file.exists() and time.monotonic() < until:
            time.sleep(.02)
        assert child_file.exists()
        child_pid = int(child_file.read_text())
        pm.terminate_process_group(leader)
        until = time.monotonic() + 2
        while time.monotonic() < until:
            path = Path(f'/proc/{child_pid}/stat')
            if not path.exists() or path.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                break
            time.sleep(.02)
        else:
            pytest.fail('TERM-ignoring worker descendant survived group termination')
    finally:
        try:
            os.killpg(leader.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        leader.wait()
        if child_pid:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_nonisolated_completed_process_does_not_signal_foreign_group(monkeypatch):
    from trex.backends import process_management as pm
    proc = Mock(pid=12345)
    monkeypatch.setattr(pm.os, 'getpgid', lambda pid: os.getpgrp())
    killpg = Mock()
    monkeypatch.setattr(pm.os, 'killpg', killpg)
    pm.terminate_process_group(proc)
    proc.terminate.assert_called_once()
    proc.kill.assert_not_called()
    killpg.assert_not_called()
