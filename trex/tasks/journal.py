"""Small content-addressed task records in the existing append-only archive."""

from __future__ import annotations

import fcntl
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .contracts import TaskEvent, content_hash


def record_event(root: Path | str, bundle_sha256: str, kind: str, value: object) -> TaskEvent:
    from ..archive import Archive

    payload = value.as_dict() if hasattr(value, "as_dict") else asdict(value) if is_dataclass(value) else value
    if not isinstance(payload, dict):
        raise ValueError("Task event payload must be an object")
    event_id = content_hash({"bundle": bundle_sha256, "kind": kind, "payload": payload})
    event = TaskEvent(event_id, bundle_sha256, kind, payload)
    archive = Archive(root)
    with (archive.root / "task_events.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = list(archive.iter_records(TaskEvent))
        if archive.read_skip_counts():
            raise ValueError("Task journal has malformed records; inspect before appending")
        if not any(previous.event_id == event_id for previous in existing):
            archive.append(event)
    return event
