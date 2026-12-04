"""Named AF2 evaluation settings; a recorded score keeps the meaning of the protocol that produced it."""
from __future__ import annotations
from .campaign_profiles import (BINDER_ALIGNED_PROFILES, CANONICAL_OBSERVATION_PROFILES,
                                goal_profile, observation_for_goal)
from .execution.artifact_paths import progress_artifact
from .identity import StorageWriteError, transient_failure


import hashlib
import json
import os
import time
import math
from collections import OrderedDict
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


#: Receipt indexes of the most recent launches annotated (concurrent Complexa slots each keep
#: theirs): {directory: (file signatures, index, {file name: (signature, receipt)})}, oldest first.
_RECEIPT_INDEX: "OrderedDict[str, tuple]" = OrderedDict()
_RECEIPT_INDEX_LAUNCHES = 8


def _receipt_index(directory):
    """{(candidate_id, pdb_sha256): (path, receipt)} of one launch's AF2 receipts, latest per structure.

    Complexa scores a temporary copy of each structure, so a receipt's file name (its path key)
    never names the final PDB; its pdb_sha256 does. Each receipt file is parsed once per file
    state (inode, size, mtime: a receipt is written by rename); a few launches stay cached.
    """
    try:
        entries = {e.name: e for e in os.scandir(directory) if e.name.endswith(".json")}
        signatures = {}
        for file_name, entry in entries.items():
            stat = entry.stat()
            signatures[file_name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    except OSError as exc:
        if transient_failure(exc):  # retried by the next pass, never "no receipt"
            raise StorageWriteError(f"list {directory}: {type(exc).__name__}: {exc}") from exc
        return {}
    name = str(directory)
    cached = _RECEIPT_INDEX.get(name)
    if cached is not None and cached[0] == signatures:
        _RECEIPT_INDEX.move_to_end(name)
        return cached[1]
    parsed = cached[2] if cached is not None else {}
    files, index, unread = {}, {}, False
    for file_name, signature in signatures.items():
        path = Path(directory) / file_name
        if file_name in parsed and parsed[file_name][0] == signature:
            receipt = parsed[file_name][1]
        else:
            receipt = None
            if signature[1] <= 65536:
                try:
                    receipt = json.loads(path.read_text())
                except OSError as exc:
                    if transient_failure(exc):  # retried by the next pass, never "no receipt"
                        raise StorageWriteError(f"read {path}: {type(exc).__name__}: {exc}") from exc
                    unread = True  # a vanished or unreadable receipt: this index is not cached
                except ValueError:
                    receipt = None
        files[file_name] = (signature, receipt)
        if not isinstance(receipt, dict):
            continue
        key = (receipt.get("candidate_id"), receipt.get("pdb_sha256"))
        when = receipt.get("timestamp")
        if (isinstance(key[1], str) and type(when) in (int, float) and math.isfinite(when)
                and (key not in index or when >= index[key][1]["timestamp"])):
            index[key] = (path, receipt)
    if unread:
        return index
    _RECEIPT_INDEX[name] = (signatures, index, files)
    _RECEIPT_INDEX.move_to_end(name)
    while len(_RECEIPT_INDEX) > _RECEIPT_INDEX_LAUNCHES:
        _RECEIPT_INDEX.popitem(last=False)
    return index


def _receipt_problem(receipt, slot, expected_actual) -> str | None:
    """Why a launch's AF2 receipt is not a record of this launch's pinned AF2 settings, or None.

    The same checks for a native final and a Complexa inline judgement: this candidate, this
    launch's progress protocol, the expected settings, no backpropagation, no initial atom
    positions, and a timestamp inside the launch.
    """
    stamp = receipt.get("timestamp")
    if receipt.get("candidate_id") != slot.cand.candidate_id:
        return "candidate"
    if (not receipt.get("launch_protocol_id")
            or receipt.get("launch_protocol_id") != getattr(slot.proc, "_trex_progress_protocol_id", None)):
        return "launch_protocol_id"
    if receipt.get("actual") != expected_actual:
        return "settings"
    if receipt.get("backprop") is not False or receipt.get("use_initial_atom_pos") is not False:
        return "backprop_or_initial_atom_pos"
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not slot.launched_at - 1 <= stamp <= time.time() + 1):
        return "timestamp"
    return None


def _inline_receipt(slot, progress, pdb_sha256):
    """(the launch's latest AF2 receipt for the structure, the model it ran, why it is not usable).

    (None, None, None) without a receipt; (receipt, None, reason) when the receipt is not a
    record of the launch's pinned settings (one multimer model, 3 recycles, initial guess).
    """
    from .af2_models import MULTIMER_MODELS
    if not isinstance(progress, Path):
        return None, None, None
    found = _receipt_index(progress_artifact(progress, "af2_protocol_receipts")).get(
        (slot.cand.candidate_id, pdb_sha256))
    if found is None:
        return None, None, None
    receipt = found[1]
    names = (receipt.get("actual") or {}).get("model_names") if isinstance(receipt.get("actual"), dict) else None
    if not (isinstance(names, list) and len(names) == 1 and names[0] in MULTIMER_MODELS):
        return receipt, None, "model_names"
    problem = _receipt_problem(receipt, slot, refilter_protocol(
        "af2_refold", model_names=names, num_recycles=3, use_initial_guess=True))
    return (receipt, None, problem) if problem else (receipt, names[0], None)


def inline_binder_aligned_rmsd(receipt, pdb_path):
    """(binder self-aligned CA RMSD of an AF2 receipt's prediction against the design, binder chain).

    The design's binder is its last chain (Complexa writes the target chains first), read as
    the canonical L reads its frozen input (``af2_observation.ca_reference``); the receipt's
    ``prediction_binder_CA`` and ``target_length`` come from the same AF2 run that produced the
    row's pLDDT and iPAE. (None, None) when the receipt records no prediction or it does not
    correspond to the design.
    """
    from .af2_observation import binder_self_aligned_rmsd, ca_reference
    predicted = receipt.get("prediction_binder_CA") if isinstance(receipt, dict) else None
    if not isinstance(predicted, list):
        return None, None
    try:
        from Bio.PDB import PDBParser
        chains = [chain.id for chain in PDBParser(QUIET=True).get_structure("design", str(pdb_path))[0]]
        if len(chains) < 2:
            return None, None
        coordinates, mapping = ca_reference(Path(pdb_path), ",".join(chains[:-1]), chains[-1])
    except (OSError, ValueError, KeyError) as exc:
        if transient_failure(exc):  # retried by the next pass, never "missing"
            raise StorageWriteError(f"read {pdb_path}: {type(exc).__name__}: {exc}") from exc
        return None, None
    binder = [c for c, m in zip(coordinates, mapping) if m["role"] == "binder"]
    if receipt.get("target_length") != len(mapping) - len(binder):
        return None, None
    value = binder_self_aligned_rmsd(predicted, binder)
    return (value, chains[-1]) if value is not None else (None, None)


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
        # A native summary without arrays/input/reference identity is not a canonical L.
        if final_sha and selected_observation_profile() not in CANONICAL_OBSERVATION_PROFILES:
            # Found by content: Complexa scores a temporary copy, so the receipt's file name never
            # names the final PDB (the same launch index as the inline model lookup).
            receipt_path, receipt = _receipt_index(progress_artifact(progress, "af2_protocol_receipts")).get(
                (slot.cand.candidate_id, final_sha), (None, None))
            if receipt is not None and (receipt.get("pdb_sha256") != final_sha or _receipt_problem(
                    receipt, slot, refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                                     num_recycles=3, use_initial_guess=True))):
                receipt = None
    except StorageWriteError:
        raise  # a transient receipt read is retried, never a row without its receipt
    except (OSError, ValueError, TypeError) as exc:
        if transient_failure(exc):  # the final PDB read: retried by the next pass, never a row without it
            raise StorageWriteError(f"read {artifact}: {type(exc).__name__}: {exc}") from exc
        receipt = None
    bins, metrics, artifacts = dict(result.bins), dict(result.metrics), dict(result.artifacts)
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
        receipt, ran, rejected = _inline_receipt(slot, progress, final_sha) if final_sha else (None, None, None)
        if ran or requested:
            bins.update(af2_model_name=ran or requested, af2_model_source="receipt" if ran else "requested")
        if rejected:
            # A receipt that is not a record of the launch's pinned settings does not name the model.
            bins["af2_model_receipt_rejected"] = rejected
            print(f"[complexa_inline] WARNING: {slot.cand.candidate_id} AF2 receipt rejected ({rejected})",
                  flush=True)
        if selected_observation_profile() in BINDER_ALIGNED_PROFILES:
            # Strict binder scRMSD is the binder self-aligned fit of the same AF2 prediction
            # (recorded in the receipt); without it the row has no strict RMSD (never a pass).
            # Complexa's own RMSD stays in complexa_native_binder_scRMSD.
            value, chain = inline_binder_aligned_rmsd(receipt, artifact) if ran else (None, None)
            metrics.pop("binder_scRMSD", None)
            if value is not None:
                metrics["binder_scRMSD"] = value
                bins["inline_binder_chain"] = chain
            else:
                bins["inline_binder_aligned_rmsd"] = "missing"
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
