"""Content-addressed exact role inputs for replay, without client credentials."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..identity import require_digest


def record_input(system: str, messages: list[dict]) -> dict:
    payload = {"schema_version": 1, "system": system, "messages": messages}
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    metadata = {"sha256": digest, "bytes": len(data)}
    root = os.environ.get("TREX_LLM_AUDIT_DIR")
    if root:
        path = Path(root) / f"{digest}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("LLM input artifact hash mismatch")
        metadata["path"] = str(path)
    return metadata


def _read_artifact(artifact, archive):
    path = Path(artifact["path"]) if artifact.get("path") else None
    if archive is not None:
        archive = Path(archive)
        if path is not None and not path.is_absolute():
            path = archive / path
        try:
            sha = require_digest(artifact.get("sha256"))
        except ValueError:
            pass
        else:
            local = archive / "llm_inputs" / f"{sha}.json"
            try:
                return local, local.read_bytes()
            except FileNotFoundError:
                if path is None or path == local:
                    return path, None
            except OSError:
                return local, None
    try:
        return path, path.read_bytes() if path else None
    except OSError:
        return path, None


def read_call_inputs(usage, archive=None):
    """Read each recorded wire artifact once. Keep its ordinal even when unverifiable."""
    checks, rounds = [], []
    for ctx in (usage or {}).get("context_calls", []):
        art = ctx.get("input_artifact") or {}
        path, raw = _read_artifact(art, archive)
        actual = hashlib.sha256(raw).hexdigest() if raw is not None else None
        verified = actual is not None and actual == art.get("sha256")
        checks.append({"path": str(path) if path else None, "expected_sha256": art.get("sha256"),
                       "actual_sha256": actual, "status": "verified" if verified else "unverified"})
        bodies = []
        if verified and not ctx.get("failure_kind"):
            try:
                wire = json.loads(raw)
                for message in wire["messages"]:
                    if message["role"] == "user":
                        content = message["content"]
                        try:
                            body = json.loads(content)
                        except ValueError:
                            body = json.loads(content.splitlines()[-1])
                        if not isinstance(body, dict):
                            raise ValueError("expected object")
                        bodies.append(body)
                marker = (bodies[-1].get("task_context") or {}).get("static_context") if bodies else None
                if isinstance(marker, dict) and marker.get("where") == "system":
                    from .context_packing import _static_header
                    from ..identity import digest
                    header = _static_header(marker.get("form"), marker.get("sha256"))
                    _, separator, encoded = wire.get("system", "").rpartition(header)
                    static = json.loads(encoded) if separator else None
                    if not isinstance(static, dict) or digest(static) != marker.get("sha256"):
                        raise ValueError("unresolved static context")
                    bodies.append(static)
            except (ValueError, IndexError, TypeError, KeyError, AttributeError):
                bodies = []
        rounds.append(bodies)
    return checks, rounds
