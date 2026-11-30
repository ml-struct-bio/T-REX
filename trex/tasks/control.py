"""Task-portfolio policy control: immutable inputs and conservative execution caps.

Read by the offline task tools (``trex task``) and by campaign config validation. The
campaign controller refuses ``TREX_POLICY_MODE=task_portfolio`` at start, so no campaign
runs under this policy; campaigns use ``legacy_su``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .contracts import finite_nonnegative
from .profiles import TaskBundle, digest, integer, load_bundle, mapping, read_yaml, text


def enabled() -> bool:
    mode = os.environ.get("TREX_POLICY_MODE", "legacy_su")
    if mode not in {"legacy_su", "task_portfolio"}:
        raise ValueError("Unknown campaign policy")
    return mode == "task_portfolio"


def instant(value: str) -> datetime:
    result = datetime.fromisoformat(text(value, "UTC cutoff").replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Cutoffs require a timezone")
    return result.astimezone(timezone.utc)


@dataclass(frozen=True)
class TaskControl:
    path: Path
    sha256: str
    bundle: TaskBundle
    budget_gpu_hours: float
    protected_gpu_hours: float
    deadline: datetime
    generation_stop: datetime
    action_caps_s: dict[str, float]
    max_evaluations_per_candidate: int
    max_pending: int
    queue_seconds: float
    max_unevaluated_candidates: int = 32
    evaluation_max_wait_s: float = 900

    def environment(self) -> dict[str, str]:
        return {"TREX_POLICY_MODE": "task_portfolio", "TREX_TASK_CONTROL": str(self.path),
                "TREX_TASK_CONTROL_SHA256": self.sha256}


def load_control(path: Path | str, *, expected_sha256: str | None = None) -> TaskControl:
    path = Path(path).expanduser().resolve()
    data, source_hash = read_yaml(path)
    mapping(data, {"schema", "bundle", "budget_gpu_hours", "protected_gpu_hours", "deadline_utc",
                   "generation_stop_utc", "action_caps_s", "max_evaluations_per_candidate", "max_pending",
                   "queue_seconds", "max_unevaluated_candidates", "evaluation_max_wait_s"}, "task control")
    if data.get("schema") != "trex.task-control.v1":
        raise ValueError("Unsupported task control schema")
    bundle = load_bundle(path.parent / text(data.get("bundle"), "control.bundle"))
    fingerprint = digest(json.dumps({"control": source_hash, "bundle": bundle.sha256}, sort_keys=True))
    if expected_sha256 is not None and expected_sha256 != fingerprint:
        raise ValueError("Task control/profile changed after campaign resolution")
    total = finite_nonnegative(data.get("budget_gpu_hours"), "budget_gpu_hours")
    reserve = finite_nonnegative(data.get("protected_gpu_hours"), "protected_gpu_hours")
    if total <= 0 or reserve >= total:
        raise ValueError("Require a positive budget larger than the protected reserve")
    deadline, generation = instant(data.get("deadline_utc")), instant(data.get("generation_stop_utc"))
    if generation > deadline:
        raise ValueError("Generation cutoff must not follow the finalization deadline")
    caps = data.get("action_caps_s")
    if not isinstance(caps, dict) or not caps:
        raise ValueError("Declare qualified action families and hard time caps")
    for family, seconds in caps.items():
        text(family, "action family")
        if not 30 <= finite_nonnegative(seconds, "action cap") <= 172800:
            raise ValueError("Action hard caps must be in 30..172800 seconds")
    return TaskControl(path, fingerprint, bundle, total, reserve, deadline, generation, caps,
                       integer(data.get("max_evaluations_per_candidate", 2), "evaluation limit"),
                       integer(data.get("max_pending", 4), "pending limit"),
                       finite_nonnegative(data.get("queue_seconds", 0), "queue_seconds"),
                       integer(data.get("max_unevaluated_candidates", 32), "unevaluated limit"),
                       finite_nonnegative(data.get("evaluation_max_wait_s", 900), "evaluation wait limit"))


def active_control() -> TaskControl:
    if not enabled():
        raise ValueError("Live task policy is not enabled")
    expected = os.environ.get("TREX_TASK_CONTROL_SHA256")
    if not expected:
        raise ValueError("Live task policy requires a frozen control hash")
    return load_control(os.environ["TREX_TASK_CONTROL"], expected_sha256=expected)


def bind_target(control: TaskControl, target_id: str, pdb_path: Path | str) -> None:
    from ..methods.contracts import target_identity

    state = control.bundle.states[control.bundle.primary_state]
    if state.target_id != target_id or not state.structure or state.conditions:
        raise ValueError("Live primary target needs matching identity and an unconditional frozen structure")
    identity = target_identity(pdb_path, state.structure["chain"])
    if identity["sha256"] != state.structure["sha256"] or identity["sequence"] != state.target_sequence:
        raise ValueError("Campaign target differs from the frozen task target")
