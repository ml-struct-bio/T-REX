"""Fixtures and helpers that ``test_failure_execution_feedback.py`` shares with other test modules."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock
from trex import planner, supervisor
from trex.tests.fixtures.lookup_dialogue import reply
from trex.tests.fixtures.planner_reply import planner_reply


def _call_role(role, evidence, monkeypatch, tmp_path):
    client = Mock()
    monkeypatch.setenv("TREX_LLM_AUDIT_DIR", str(tmp_path / "inputs"))
    if role == "planner":
        client.chat.return_value = reply(planner_reply(rationale="Offline fixture"))
        monkeypatch.setattr(planner, "create_client", lambda *args, **kwargs: client)
        output = planner.call_planner(evidence, [], [], tick_id_int=2)
    else:
        client.chat.return_value = reply({
            "abstain": True, "confidence": .7,
            "mode_mixture": {"exploit": 0, "rescue": 0, "explore": 1},
            "candidate_decisions": [], "actions": [], "rationale": "Offline fixture"})
        monkeypatch.setattr(supervisor, "create_client", lambda *args, **kwargs: client)
        output = supervisor.call_supervisor(evidence, [], [])
    assert output.valid, output.fail_reason
    assert client.chat.call_count == 1
    audit = output.usage["input_artifact"]
    data = Path(audit["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == audit["sha256"]
    saved = json.loads(data)
    # Inspect what the mock actually received, not just the pre-send audit.
    assert client.chat.call_args.args[0] == saved["messages"]
    assert client.chat.call_args.kwargs["system"] == saved["system"]
    return json.loads(saved["messages"][0]["content"]), saved, output
