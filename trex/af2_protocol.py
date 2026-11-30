"""Named AF2 evaluation settings; a recorded score keeps the meaning of the protocol that produced it."""
from __future__ import annotations
from .campaign_profiles import (CANONICAL_OBSERVATION_PROFILES,
                                goal_profile, observation_for_goal)
from .execution.artifact_paths import progress_artifact


import hashlib
import json
import os
import time
import math


def selected_observation_profile() -> str:
    value = os.environ.get("TREX_CANONICAL_OBSERVATION_PROFILE")
    if value is None:
        value = observation_for_goal(goal_profile())
    if value not in {"native_af2", *CANONICAL_OBSERVATION_PROFILES}:
        raise ValueError("Unknown canonical observation profile")
    return value


def selected_protocol() -> str:
    value = os.environ.get("TREX_AF2_PROTOCOL")
    if value is None:
        goal_profile()  # profile validation: raises on an unsupported value
        value = "af2_refold"
    if value not in {"af2_legacy_refold", "af2_refold"}:
        raise ValueError("Unknown TREX_AF2_PROTOCOL")
    return value


def refilter_protocol(profile, *, model_names, num_recycles, use_initial_guess, use_multimer=True):
    if profile not in {"af2_legacy_refold", "af2_refold"}:
        raise ValueError("Unknown AF2 protocol")
    return {"id": profile, "use_bfloat16": profile == "af2_refold",
            "use_remat": profile == "af2_refold", "rm_binder_seq": profile == "af2_refold",
            "query_sequence": "input_pdb_wildtype", "model_names": list(model_names),
            "num_recycles": num_recycles, "use_initial_guess": bool(use_initial_guess),
            "use_multimer": bool(use_multimer), "dropout": False, "sample_models": False}


def effective_refilter_protocol(profile, config_delta=None):
    """Resolve the settings used by the AF2 launcher and its observation cards."""
    delta = config_delta or {}
    return refilter_protocol(profile,
        model_names=str(delta.get("model_names", "model_1_multimer_v3")).split(","),
        num_recycles=int(delta.get("num_recycles", 3)),
        use_initial_guess=bool(int(delta.get("use_initial_guess", 1))))


def protocol_hash(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def annotate_native_result(slot, result):
    """Only a matching final artifact and observed settings establish identity.

    Progress metrics never become results here. The backend parser must already
    have produced a final ResultRecord and a usable structure.
    """
    from dataclasses import replace
    from pathlib import Path
    progress = getattr(slot.proc, "_trex_progress_path", None)
    artifact = result.artifacts.get("pdb_path")
    receipt = None
    receipt_path = None
    try:
        if artifact and isinstance(progress, Path):
            pdb = Path(artifact).resolve()
            key = hashlib.sha256(str(pdb).encode()).hexdigest()
            receipt_path = progress_artifact(progress, "af2_protocol_receipts") / (key + ".json")
            if receipt_path.is_file() and receipt_path.stat().st_size <= 65536:
                receipt = json.loads(receipt_path.read_text())
                expected = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                             num_recycles=3, use_initial_guess=True)
                if not (receipt.get("candidate_id") == slot.cand.candidate_id
                        and receipt.get("launch_protocol_id") == getattr(slot.proc, "_trex_progress_protocol_id", None)
                        and receipt.get("launch_protocol_id")
                        and receipt.get("actual") == expected
                        and receipt.get("backprop") is False
                        and receipt.get("use_initial_atom_pos") is False
                        and isinstance(receipt.get("timestamp"), (int, float))
                        and math.isfinite(receipt["timestamp"])
                        and slot.launched_at - 1 <= receipt["timestamp"] <= time.time() + 1
                        and receipt.get("pdb_sha256") == hashlib.sha256(pdb.read_bytes()).hexdigest()):
                    receipt = None
    except (OSError, ValueError, TypeError):
        receipt = None
    bins, metrics, artifacts = dict(result.bins), dict(result.metrics), dict(result.artifacts)
    # A native summary without arrays/input/reference identity is not a canonical L.
    if selected_observation_profile() in CANONICAL_OBSERVATION_PROFILES:
        receipt = None
    if receipt:
        bins.update(scoring_protocol_id="af2_refold", scoring_protocol_status="verified",
                    scoring_protocol_sha256=protocol_hash(receipt["actual"]))
        artifacts["af2_protocol_receipt"] = str(receipt_path)
    else:
        bins["scoring_protocol_status"] = "native_unrecorded"
        if selected_protocol() == "af2_refold":
            bins["scoring_protocol_status"] = "missing_or_mismatched"
            bins["needs_canonical_score_conversion"] = "1"
            for key in ("pLDDT", "iPAE", "binder_scRMSD"):
                if key in metrics:
                    metrics["unverified_" + key] = metrics.pop(key)
    return replace(result, bins=bins, metrics=metrics, artifacts=artifacts)
