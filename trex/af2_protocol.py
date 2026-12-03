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
from pathlib import Path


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


def complexa_inline_settings(candidate_id, campaign_seed, observation_profile=None):
    """Launch-pinned AF2 settings of Complexa's own check (the launch's drawn multimer model).

    Complexa's AF2 reward runs that one AF2-Multimer model, 3 recycles, initial guess, on the
    design's own structure; the overrides are the launch's exact Hydra settings.
    """
    from .af2_models import MULTIMER_MODELS
    from .backends.complexa import canonical_af2_overrides, reward_model_index
    profile = observation_profile if observation_profile is not None else selected_observation_profile()
    index = reward_model_index(candidate_id, campaign_seed, profile)
    return {"id": "complexa_af2folding_inline", "overrides": canonical_af2_overrides(index),
            "model_names": [MULTIMER_MODELS[index]], "num_recycles": 3, "use_initial_guess": True,
            "use_multimer": True}


def complexa_inline_scope():
    """The scope of every Complexa inline judgement: its settings with the drawn model replaced by
    the drawing rule, so one scope holds every model (the model itself is ``af2_model_name``)."""
    from .af2_models import CANDIDATE_HASH_MODEL_RULE
    from .backends.complexa import canonical_af2_overrides
    return {"id": "complexa_af2folding_inline",
            "overrides": [o for o in canonical_af2_overrides(0) if ".model_nums=" not in o],
            "model_names": CANDIDATE_HASH_MODEL_RULE, "num_recycles": 3, "use_initial_guess": True,
            "use_multimer": True}


#: The receipt index of the launch being annotated:
#: {(directory, mtime_ns): {(candidate_id, pdb_sha256): (receipt path, receipt)}}.
_RECEIPT_INDEX: dict = {}


def _receipt_index(directory):
    """{(candidate_id, pdb_sha256): (path, receipt)} of one launch's AF2 receipts, latest per structure.

    Complexa scores a temporary copy of each structure, so a receipt's file name (its path key)
    never names the final PDB; its pdb_sha256 does. Read once per launch (directory state).
    """
    try:
        key = (str(directory), directory.stat().st_mtime_ns)
    except OSError:
        return {}
    index = _RECEIPT_INDEX.get(key)
    if index is None:
        index = {}
        for path in directory.glob("*.json"):
            try:
                if path.stat().st_size > 65536:
                    continue
                receipt = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            key_ = (receipt.get("candidate_id"), receipt.get("pdb_sha256"))
            stamp = receipt.get("timestamp")
            if (isinstance(key_[1], str) and type(stamp) in (int, float) and math.isfinite(stamp)
                    and (key_ not in index or stamp >= index[key_][1]["timestamp"])):
                index[key_] = (path, receipt)
        _RECEIPT_INDEX.clear()  # one launch's finals are annotated together
        _RECEIPT_INDEX[key] = index
    return index


def _receipt_model(progress, candidate_id, pdb_sha256):
    """The model this launch's latest AF2 receipt for the structure says Complexa's check ran, or None."""
    if not isinstance(progress, Path):
        return None
    index = _receipt_index(progress_artifact(progress, "af2_protocol_receipts"))
    receipt = (index.get((candidate_id, pdb_sha256)) or (None, {}))[1]
    names = (receipt.get("actual") or {}).get("model_names")
    if (isinstance(names, list) and len(names) == 1
            and isinstance(names[0], str)):
        return names[0]
    return None


def annotate_native_result(slot, result, *, campaign_seed=None):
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
    final_sha = None
    try:
        if artifact and isinstance(progress, Path):
            pdb = Path(artifact).resolve()
            final_sha = hashlib.sha256(pdb.read_bytes()).hexdigest()
            # Found by content: Complexa scores a temporary copy, so the receipt's file name never
            # names the final PDB (the same launch index as the inline model lookup).
            receipt_path, receipt = _receipt_index(progress_artifact(progress, "af2_protocol_receipts")).get(
                (slot.cand.candidate_id, final_sha), (None, None))
            if receipt is not None:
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
                        and receipt.get("pdb_sha256") == final_sha):
                    receipt = None
    except (OSError, ValueError, TypeError):
        receipt = None
    bins, metrics, artifacts = dict(result.bins), dict(result.metrics), dict(result.artifacts)
    # A native summary without arrays/input/reference identity is not a canonical L.
    if selected_observation_profile() in CANONICAL_OBSERVATION_PROFILES:
        receipt = None
    from .campaign_profiles import COMPLEXA_INLINE_SCORE_SOURCE, complexa_inline_profile
    if (complexa_inline_profile(selected_observation_profile())
            and bins.get("strict_score_source") == COMPLEXA_INLINE_SCORE_SOURCE):
        # Complexa designs are judged by Complexa's own AF2 check on the launch's drawn model
        # (pinned at launch); the controller then verifies the structure.
        scope = complexa_inline_scope()
        bins.update(scoring_protocol_status="complexa_inline_launch_pinned", scoring_protocol_id=scope["id"],
                    scoring_protocol_sha256=protocol_hash(scope))
        requested = (complexa_inline_settings(slot.cand.candidate_id, campaign_seed)["model_names"][0]
                     if campaign_seed is not None else None)
        ran = _receipt_model(progress, slot.cand.candidate_id, final_sha) if final_sha else None
        if ran or requested:
            bins.update(af2_model_name=ran or requested, af2_model_source="receipt" if ran else "requested")
        if ran is not None and requested is not None and ran != requested:
            # Still one AF2-Multimer judgement: kept, flagged and counted in final_su.json.
            bins.update(af2_model_requested=requested, af2_model_mismatch="1")
            print(f"[complexa_inline] WARNING: {slot.cand.candidate_id} requested {requested} but its AF2 "
                  f"receipt ran {ran}; the row keeps the model that ran", flush=True)
        return replace(result, bins=bins, metrics=metrics, artifacts=artifacts)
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
