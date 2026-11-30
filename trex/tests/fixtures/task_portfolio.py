"""Fixtures and helpers that ``test_task_portfolio.py`` shares with other test modules."""
from __future__ import annotations

import yaml
from trex.tasks.profiles import SCHEMA, load_bundle


PROTOCOL_HASH = "f" * 64


def write_bundle(tmp_path, *, size=2, paired=True, submission=None, risk_caps=None):
    root = tmp_path / "profiles"
    root.mkdir()
    target = {"primary_state": "state_a", "states": {
        "state_a": {"target_id": "toy_a", "sequence": "AHH"},
        "state_b": {"target_id": "toy_b", "sequence": "AHA"}}, "priors": []}
    objectives = [{"id": "primary", "metric": "af2.ipae", "states": ["state_a"], "required": True}]
    if paired:
        objectives.append({"id": "paired", "metric": "af2.ipae", "states": ["state_a", "state_b"], "required": True})
    task = {"protocol_id": "fixture_v1", "protocol_sha256": PROTOCOL_HASH,
            "objectives": objectives, "portfolio": {"size": size, "risk_caps": risk_caps or {}}}
    payload = {"schema": SCHEMA, "name": "generic_test", "target": "target.yaml", "task": "task.yaml"}
    if submission is not None:
        payload["submission"] = "submission.yaml"
        (root / "submission.yaml").write_text(yaml.safe_dump(submission))
    for name, value in (("bundle.yaml", payload), ("target.yaml", target), ("task.yaml", task)):
        (root / name).write_text(yaml.safe_dump(value))
    return load_bundle(root / "bundle.yaml")


def review_for(state):
    return {"schema": "trex.portfolio-review.v1", "snapshot_id": state.snapshot_id,
            "reviewer": "test researcher", "candidates": {
                entry.candidate_id: {"sequence_sha256": entry.sequence_sha256, "approved": True,
                                    "eligible": True, "accept_incomplete": True,
                                    "rationale": "Reviewed origin and acknowledged computational uncertainty"}
                for entry in state.ranked}}
