"""Operator stop during a local Qwen call: real HTTP boundaries, CPU only."""
import json
import subprocess
import sys
import time

import pytest

from trex.execution.provider_budget import ProviderBudget
from trex.llm import local_server, openai_client
from trex.tests.fixtures.campaign_control import bridge, campaign  # noqa: F401
from trex.tests.fixtures.tranche_loop_async import harness, _finish  # noqa: F401

SERVER = r"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
root, mode = Path(sys.argv[1]), sys.argv[2]
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  self.rfile.read(int(self.headers.get('Content-Length', '0')))
  with (root/'requests').open('a') as f: f.write('request\n')
  if mode == 'slow': time.sleep(60)
  body = b'null'
  self.send_response(200); self.send_header('Content-Type','application/json')
  self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
 def log_message(self, *args): pass
server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
(root/'port').write_text(str(server.server_address[1]))
server.serve_forever()
"""

@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    processes = []
    def start(mode, owned=False):
        root = tmp_path / mode
        root.mkdir()
        proc = subprocess.Popen([sys.executable, '-c', SERVER, str(root), mode], start_new_session=True)
        processes.append(proc)
        until = time.monotonic() + 5
        while not (root/'port').exists() and time.monotonic() < until:
            time.sleep(.02)
        port = (root/'port').read_text()
        if owned:
            monkeypatch.setattr(local_server, '_OWNED_SERVER', {'proc': proc, 'log': str(root/'server.log')})
        import httpx
        # As in production (trex.llm.registry): a local server is never reached through a proxy.
        client = openai_client.OpenAIClient(model='Qwen/Qwen3.6-27B-FP8',
            base_url=f'http://127.0.0.1:{port}/v1', api_key='local-only',
            http_client=httpx.Client(trust_env=False),
            check_local_context=True, max_retries=1, timeout=20)
        monkeypatch.setattr('trex.llm.context_guard.check_context', lambda *a, **kw: {})
        return client, root, proc
    yield start
    from trex.backends.process_management import terminate_process_group
    for proc in processes:
        terminate_process_group(proc)


def test_null_http_response_records_failed_attempt_with_unknown_usage(endpoint, tmp_path, monkeypatch):
    client, root, _ = endpoint('null')
    budget = ProviderBudget(tmp_path/'budget')
    budget.initialize({'max_attempts':3, 'max_output_tokens_per_call':32768, 'max_prompt_bytes':500000})
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(budget.root))
    with pytest.raises(Exception) as caught:
        client.chat([{'role':'user', 'content':'fixture'}])
    attempt, = json.loads(budget.path.read_text())['attempts'].values()
    assert attempt['status'] == 'incomplete' and attempt['failure'], attempt
    assert caught.value.usage['failure_kind'] == 'provider_error'
    assert caught.value.usage['attempt_count'] == 1
    assert caught.value.usage['input_tokens'] is None
    assert caught.value.usage['output_tokens'] is None
    assert caught.value.usage['cost_usd'] is None
    assert (root/'requests').read_text().splitlines() == ['request']


def test_operator_stop_closes_cutoff_with_real_local_http_call(endpoint, harness, campaign, monkeypatch):
    from trex.execution import cutoff, provider_budget
    # Restore the real budget: the loop harness replaces its polling collaborator.
    monkeypatch.setattr(provider_budget, 'ProviderBudget', ProviderBudget)
    adapter, _ = campaign
    loop = harness.make('async')
    loop.archive, loop.target, loop.tranches = adapter.archive, adapter.target, adapter
    (adapter.archive.root.parent/'controller_config.json').write_text(json.dumps({'completion_policy':cutoff.POLICY}))
    client, root, proc = endpoint('slow', owned=True)
    budget = ProviderBudget(root/'budget')
    budget.initialize({'max_attempts':3, 'max_output_tokens_per_call':32768, 'max_prompt_bytes':500000})
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(budget.root))
    errors = []
    def decision():
        try:
            return client.chat([{'role':'user','content':'fixture'}])
        except Exception as exc:
            errors.append(exc)
            return {'planner':{'valid':False, 'fail_reason':str(exc)}}
    loop.runner.start({'tick_id':'qwen-inflight'}, decision)
    until = time.monotonic() + 5
    while not (root/'requests').exists() and time.monotonic() < until:
        time.sleep(.02)
    assert (root/'requests').exists()
    try:
        deadline = time.time() + 20 * len(loop.pool) + 1
        receipt = loop.close_allocation(deadline=deadline, reason='operator stop fixture', stop_provider_calls=True)
        assert receipt['status'] == 'closed', receipt
        assert receipt['unresolved_decision'] is None
        assert proc.poll() is not None
        assert len(errors) == 1 and errors[0].usage['failure_kind'] == 'stopped'
        assert errors[0].usage['attempt_count'] == 1
        attempt, = json.loads(budget.path.read_text())['attempts'].values()
        assert attempt['status'] == 'incomplete' and 'shutdown' in attempt['failure']
        assert attempt['usage'] is None
        assert (root/'requests').read_text().splitlines() == ['request']
    finally:
        proc.kill() if proc.poll() is None else None
        proc.wait()
        _finish(loop)


def test_operator_stop_never_terminates_unowned_endpoint(endpoint, monkeypatch):
    _, _, proc = endpoint('null')
    monkeypatch.setattr(local_server, '_OWNED_SERVER', {})
    assert local_server.stop_owned_server() is False
    assert proc.poll() is None


def test_stop_does_not_turn_budget_denial_into_a_sent_attempt(endpoint, tmp_path, monkeypatch):
    from trex.execution.provider_budget import ProviderAdmissionDenied
    client, root, _ = endpoint('null')
    budget = ProviderBudget(tmp_path/'exhausted-budget')
    budget.initialize({'max_attempts':1, 'max_output_tokens_per_call':32768, 'max_prompt_bytes':500000})
    token = budget.reserve(prompt='prior', max_output_tokens=8)
    budget.finish(token, usage=None, failure='prior failure')
    monkeypatch.setenv('TREX_PROVIDER_BUDGET_ROOT', str(budget.root))
    monkeypatch.setattr(local_server, '_OWNED_SERVER', {'stopped':True})
    with pytest.raises(ProviderAdmissionDenied):
        client.chat([{'role':'user','content':'fixture'}])
    assert len(json.loads(budget.path.read_text())['attempts']) == 1
    assert not (root/'requests').exists()
