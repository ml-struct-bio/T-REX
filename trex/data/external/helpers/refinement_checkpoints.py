"""Durable completed-sample artifacts; no score, qualification or search change.

Copied into the reviewed native checkout. Only enabled by T-REX's launch-scoped
progress environment. Commit artifact bytes before the manifest; incomplete
writes have no manifest and cannot be reported as completed work.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def _atomic(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def begin_refinement(sample_count):
    progress = os.environ.get("TREX_AF2_PROGRESS_JSONL")
    candidate = os.environ.get("TREX_CANDIDATE_ID")
    protocol = os.environ.get("TREX_AF2_PROGRESS_PROTOCOL_ID")
    if not (progress and candidate and protocol):
        return None
    directory = Path(progress).parent / "refinement_checkpoints" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    phase = {"schema_version": 1, "candidate_id": candidate, "launch_protocol_id": protocol,
             "started_at": time.time(), "sample_count": int(sample_count),
             "phase": "sequence_refinement_before_final_reward_and_filter"}
    _atomic(directory / "phase.json", json.dumps(phase, sort_keys=True).encode())
    return directory


def persist_completed_sample(directory, index, source_pdb, refined_pdb):
    if directory is None:
        return
    phase = json.loads((directory / "phase.json").read_text())
    if not 0 <= int(index) < phase["sample_count"]:
        raise ValueError("Refinement checkpoint index outside phase")
    source = Path(source_pdb).read_bytes()
    payload = Path(refined_pdb).read_bytes()
    if not payload:
        raise ValueError("Empty refinement checkpoint")
    artifact = directory / f"sample_{int(index):06d}.pdb"
    manifest = artifact.with_suffix(".json")
    data = {**phase, "sample_index": int(index), "completed_at": time.time(),
            "input_sha256": hashlib.sha256(source).hexdigest(),
            "artifact": artifact.name, "artifact_sha256": hashlib.sha256(payload).hexdigest(),
            "evaluation_status": "pending_final_reward_and_filter", "su_eligible": False}
    # A repeated completion may confirm the same bytes; it must never overwrite
    # a different result under the same sample identity.
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["artifact_sha256"] != data["artifact_sha256"] or old["input_sha256"] != data["input_sha256"]:
            raise ValueError("Conflicting refinement checkpoint")
        return
    _atomic(artifact, payload)
    _atomic(manifest, json.dumps(data, sort_keys=True).encode())
