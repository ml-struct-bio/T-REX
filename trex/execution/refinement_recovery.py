"""Archive completed pre-evaluation artifacts without making them scoreable."""
import hashlib
import json
import math
from pathlib import Path

from .artifact_paths import progress_artifact


def _completed_checkpoints(slot, now=float("inf")):
    progress = getattr(slot.proc, "_trex_progress_path", None)
    protocol = getattr(slot.proc, "_trex_progress_protocol_id", None)
    if not isinstance(progress, Path) or not protocol:
        return []
    root = progress_artifact(progress, "refinement_checkpoints")
    rows = []
    for path in sorted(root.glob("*/sample_*.json")):
        try:
            if path.stat().st_size > 16384:
                continue
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                continue
            started, completed = data.get("started_at"), data.get("completed_at")
            if (not all(type(v) in (int, float) and math.isfinite(v) for v in (started, completed))
                    or not slot.launched_at <= started <= completed <= now):
                continue
            if (data.get("candidate_id") != slot.cand.candidate_id
                    or data.get("launch_protocol_id") != protocol
                    or data.get("started_at", 0) < slot.launched_at
                    or data.get("su_eligible") is not False
                    or data.get("evaluation_status") != "pending_final_reward_and_filter"):
                continue
            artifact = path.parent / data["artifact"]
            if not artifact.resolve().is_relative_to(root.resolve()):
                continue
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != data["artifact_sha256"]:
                continue
            rows.append({"manifest": str(path), "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "started_at": started, "completed_at": completed,
                         "artifact": str(artifact), "artifact_sha256": data["artifact_sha256"]})
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return rows


def checkpoint_evidence(slot):
    rows = _completed_checkpoints(slot)
    if not rows:
        return {}, {}
    return ({"completed_refinement_checkpoints": str(len(rows)),
             "refinement_checkpoint_status": "preserved_before_final_reward_and_filter_not_SU"},
            {"refinement_checkpoint_manifests": json.dumps(rows, sort_keys=True)})


def checkpoint_progress(slot, *, now, ceiling_s):
    """Unique persisted work, with an observed-duration bounded next-sample gap.

    Never renew from a heartbeat, phase start, duplicate completion or log mtime.
    The caller still enforces the 2x launch cap and the campaign deadline.
    """
    rows = _completed_checkpoints(slot, now)
    if not rows:
        return None
    previous = {}
    durations = []
    for row in sorted(rows, key=lambda r: r["completed_at"]):
        phase = str(Path(row["manifest"]).parent)
        prior = previous.get(phase, row["started_at"])
        durations.append(row["completed_at"] - prior)
        previous[phase] = row["completed_at"]
    gap = max(1800.0, min(float(ceiling_s), 1.25 * max(durations)))
    return len(rows), max(r["completed_at"] for r in rows), gap
