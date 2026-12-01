"""The Supervisor's stated lease stop margin matches the watcher's kill slack."""
from pathlib import Path

from trex.execution.resource_watch import kill_slack_s


def test_supervisor_prompt_states_the_kill_slack():
    text = (Path(__file__).resolve().parents[1] / "data" / "config" / "prompts" / "structural.yaml").read_text()
    assert f"about {round(kill_slack_s(3600))} s before its" in text
