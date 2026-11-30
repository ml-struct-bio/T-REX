"""Fixtures and helpers that ``test_simple_controller_role_time.py`` shares with other test modules."""

import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock
from trex import supervisor
from trex.execution import campaign_runtime as runtime
from trex.llm import lookup_dialogue as dialogue
from trex.tests.fixtures.campaign_control import campaign


TIMEOUT_S = 100.0


def _supervise(campaign, monkeypatch, provider, *, pack=None, recover=True):
    """Real Supervisor dialogue with a mock provider and a controllable monotonic clock."""
    adapter, evidence = campaign
    clock = {"now": 1000.0, "begun": 1000.0}
    monkeypatch.setattr(dialogue, "_recovering", lambda: recover)
    monkeypatch.setattr(dialogue, "time", SimpleNamespace(monotonic=lambda: clock["now"], time=time.time))
    if pack is not None:
        real = dialogue.pack_request
        monkeypatch.setattr(dialogue, "pack_request", lambda *a, **k: pack(clock) or real(*a, **k))
    client, timeouts = MagicMock(), []
    client.chat.side_effect = lambda messages, **kw: provider(clock, evidence)
    monkeypatch.setattr(supervisor, "create_client", lambda *a, **kw: timeouts.append(kw["timeout"]) or client)
    out = supervisor.call_supervisor(evidence, [], [], cfg=supervisor.SupervisorCallConfig(timeout_s=TIMEOUT_S),
                                     context_resolver=partial(runtime.resolve_context_refs, adapter,
                                                              evidence.task_context))
    return out, client, timeouts
