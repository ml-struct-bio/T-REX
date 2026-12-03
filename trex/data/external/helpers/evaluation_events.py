"""AF2 verification and durable, worker-local campaign progress.

No GPU imports. Under the strict verification contract a failed verifier is
not a reward (neither zero nor infinity): the caller raises before any
ranking/resampling receives an invalid result. Without it, upstream
warn-and-continue behavior is unchanged.
"""

import json
import math
import os
import time
from pathlib import Path

# iPAE/31 is a normalized distance, not a probability. AF2's 64-bin PAE head
# has its last bin center at 31.75 A, so the normalized maximum is 31.75/31.
AF2_PAE_NORM_MAX = 31.75 / 31.0
METRIC_RANGE_ATOL = 1e-6


class AF2EvaluationError(RuntimeError):
    """The AF2 verifier did not produce a complete finite observation."""


def strict_af2_verification():
    """Fail-closed AF2 verification is opted into by the launcher.

    T-REX Complexa launches export TREX_AF2_STRICT_VERIFICATION=1. Any other
    value keeps the upstream warn-and-continue reward behavior.
    """
    return os.environ.get("TREX_AF2_STRICT_VERIFICATION", "").strip() == "1"


def canonical_af2_metrics(result):
    rewards = result.get("reward") or {}
    try:
        metrics = {
            "pLDDT": 100.0 * float(rewards["plddt_log"]),
            "iPAE": float(rewards["i_pae"]),
            "binder_scRMSD": float(rewards["rmsd"]),
        }
        total = float(result["total_reward"])
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise AF2EvaluationError("AF2 result is missing scalar canonical metrics/reward") from exc
    if not all(math.isfinite(x) for x in (*metrics.values(), total)):
        raise AF2EvaluationError("AF2 result has non-finite canonical metrics/reward")
    if not (0 <= metrics["pLDDT"] <= 100
            and 0 <= metrics["iPAE"] <= AF2_PAE_NORM_MAX + METRIC_RANGE_ATOL
            and metrics["binder_scRMSD"] >= 0):
        raise AF2EvaluationError("AF2 result has out-of-range canonical metrics")
    return metrics


def emit_af2_event(pdb_path, *, result=None, error=None, model="af2folding"):
    """Append and fsync one observation; no event is emitted without a configured path.

    A worker-local append file avoids shared-archive writes. Template/search
    protocol identity is supplied by the launcher and cannot be inferred from
    metric values. Errors remain errors and never carry synthetic metrics.
    """
    event_path = os.environ.get("TREX_AF2_PROGRESS_JSONL")
    if not event_path:
        return
    protocol_id = os.environ.get("TREX_AF2_PROGRESS_PROTOCOL_ID")
    if not protocol_id:
        raise AF2EvaluationError("Progress path configured without protocol identity")
    candidate_id = os.environ.get("TREX_CANDIDATE_ID")
    if not candidate_id:
        raise AF2EvaluationError("Progress path configured without candidate identity")
    payload = {
        "schema_version": 1,
        "event": "error" if error is not None else "progress",
        "timestamp": time.time(),
        "protocol_id": protocol_id,
        "candidate_id": candidate_id,
        "trial_id": str(Path(pdb_path).resolve()),
        "phase": "af2_score",
        "completed_work": 0 if error is not None else 1,
        "model": model,
    }
    if error is not None:
        payload.update(error_type=type(error).__name__, error_message=str(error)[:4000])
    else:
        canonical = canonical_af2_metrics(result)
        payload["canonical_metrics"] = canonical
        payload["metrics"] = {
            "plddt": canonical["pLDDT"],
            "ipae": 31.0 * canonical["iPAE"],
            "binder_scrmsd": canonical["binder_scRMSD"],
        }
        iptm = (result.get("reward") or {}).get("i_ptm_log")
        if iptm is not None:
            iptm = float(iptm)
            if math.isfinite(iptm) and 0 <= iptm <= 1:
                payload["metrics"]["iptm"] = iptm
    encoded = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode()
    fd = os.open(event_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(fd, encoded) != len(encoded):
            raise OSError("Incomplete AF2 progress write")
        os.fsync(fd)
    finally:
        os.close(fd)


def _predicted_binder_ca(model, target_length):
    """Binder CA coordinates (A) of the model's last prediction as [[x, y, z], ...], or None."""
    try:
        import numpy as np
        positions = np.asarray(model.aux["atom_positions"], dtype=np.float32)
        if positions.ndim != 3 or positions.shape[1] < 2 or positions.shape[2] != 3:
            return None
        binder = positions[target_length:, 1, :]
        if not len(binder) or not np.isfinite(binder).all():
            return None
        return [[float(x) for x in row] for row in binder]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def emit_protocol_receipt(pdb_path, evaluator, *, requires_grad, sequence):
    """Record observed AF2 settings before the native evaluator clears its inputs."""
    event_path = os.environ.get("TREX_AF2_PROGRESS_JSONL")
    if not event_path:
        return
    import hashlib
    model = evaluator.model
    numbers = evaluator.model_nums
    if isinstance(numbers, int):
        numbers = [numbers]
    names = [model._model_names[int(i)] for i in numbers]
    target_length = int(model._lengths[0])
    binder_mask = model._inputs["rm_template_seq"][target_length:]
    rm_binder_seq = bool(len(binder_mask) and all(bool(x) for x in binder_mask))
    actual = {
        "id": "af2_refold", "use_bfloat16": bool(model._args["use_bfloat16"]),
        "use_remat": bool(model._args["use_remat"]), "rm_binder_seq": rm_binder_seq,
        "query_sequence": "input_pdb_wildtype" if sequence is None else "provided_sequence",
        "model_names": names, "num_recycles": int(evaluator.num_recycles),
        "use_initial_guess": bool(evaluator.use_initial_guess),
        "use_multimer": bool(evaluator.use_multimer),
        "dropout": bool(model.opt.get("dropout", False)),
        "sample_models": bool(requires_grad) if sequence is not None else False,
    }
    pdb = Path(pdb_path).resolve()
    receipt = {"schema_version": 1, "candidate_id": os.environ.get("TREX_CANDIDATE_ID"),
               "launch_protocol_id": os.environ.get("TREX_AF2_PROGRESS_PROTOCOL_ID"),
               "pdb_path": str(pdb), "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(),
               "timestamp": time.time(), "actual": actual,
               "backprop": bool(requires_grad),
               "use_initial_atom_pos": bool(evaluator.use_initial_atom_pos)}
    binder_ca = _predicted_binder_ca(model, target_length)
    if binder_ca is not None:
        # The prediction's binder CA coordinates (target first, then binder, as ColabDesign
        # orders them), so the caller can compute a binder self-aligned RMSD against the
        # design without a saved refolded structure. Recorded only; the reward is unchanged.
        receipt.update(target_length=target_length, prediction_binder_CA=binder_ca)
    directory = Path(event_path).parent / "af2_protocol_receipts"
    directory.mkdir(exist_ok=True)
    key = hashlib.sha256(str(pdb).encode()).hexdigest()
    destination = directory / (key + ".json")
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(receipt, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)
