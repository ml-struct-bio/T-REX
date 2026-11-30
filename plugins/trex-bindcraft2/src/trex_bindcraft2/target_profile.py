"""Operator-owned two-target profiles; pH requests are never model inputs."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

from .structures import input_identity, sha256

PROFILE_ENV = "TREX_BINDCRAFT2_TARGET_PROFILE"
SCHEMA = "trex.bindcraft2.targets.v1"
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")


def read_profile(context, details, validate_tokens):
    """Return validated states without writing files or importing the backend."""
    raw = os.environ.get(PROFILE_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"{PROFILE_ENV} must be absolute")
    profile = json.loads(path.read_text())
    allowed = {"schema", "primary", "targets", "evaluation_conditions"}
    if not isinstance(profile, dict) or set(profile) - allowed or profile.get("schema") != SCHEMA:
        raise ValueError("Invalid/unknown target profile schema or fields")
    states = profile.get("targets")
    if not isinstance(states, list) or len(states) != 2:
        raise ValueError("Opt-in profile requires exactly two positive structured targets")
    names, target_ids, normalized = set(), set(), []
    for state in states:
        required = {"name", "target_id", "pdb", "chain", "hotspots", "taxon_id"}
        allowed = required | {"coldspots", "weight", "pdb_sha256"}
        if not isinstance(state, dict) or not required <= set(state) or set(state) - allowed:
            raise ValueError("Invalid target profile fields; pH/detarget settings are unsupported")
        name, target_id = state["name"], state["target_id"]
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in names:
            raise ValueError("Target names must be unique safe identifiers")
        if not isinstance(target_id, str) or not target_id.strip() or target_id in target_ids:
            raise ValueError("Target IDs must be unique nonempty strings")
        names.add(name)
        target_ids.add(target_id)
        chain = state["chain"]
        if not isinstance(chain, str) or not re.fullmatch(r"[A-Za-z0-9]", chain):
            raise ValueError("Each target needs one explicit author chain")
        if chain == details["binder_chain"]:
            raise ValueError("Secondary target chain collides with binder chain")
        pdb = Path(state["pdb"])
        if not pdb.is_absolute():
            raise ValueError("Profile target PDB paths must be absolute")
        identity = input_identity(pdb, chain)
        if "pdb_sha256" in state and identity["sha256"] != state["pdb_sha256"]:
            raise ValueError("Profile target PDB differs from its pinned checksum")
        if any(n < 1 or n > 9999 for n in identity["residue_numbers"]):
            raise ValueError("Target residue numbers do not fit the canonical PDB route")
        hot, cold = state["hotspots"], state.get("coldspots", [])
        if not isinstance(hot, list) or not isinstance(cold, list):
            raise ValueError("Hotspots/coldspots must be explicit lists")
        hot, cold = validate_tokens(hot, identity), validate_tokens(cold, identity)
        if set(hot) & set(cold):
            raise ValueError("Hotspots and coldspots overlap")
        weight, taxon = state.get("weight", 1.0), state["taxon_id"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Target weights must be finite and positive")
        if isinstance(taxon, bool) or not isinstance(taxon, int) or taxon <= 0:
            raise ValueError("Explicit positive NCBI taxon_id is required")
        normalized.append({"name": name, "target_id": target_id, "target": identity,
                           "hotspots": hot, "coldspots": cold, "weight": float(weight),
                           "taxon_id": taxon, "objective": "target"})
    primary = next((s for s in normalized if s["name"] == profile.get("primary")), None)
    if primary is None:
        raise ValueError("Primary target must be present in profile")
    if (primary["target_id"] != context.target.target_id
            or primary["target"]["sha256"] != details["identity"]["sha256"]
            or primary["target"]["chain"] != details["identity"]["chain"]
            or set(primary["hotspots"]) != set(details["hotspots"])
            or set(primary["coldspots"]) != set(details["coldspots"])):
        raise ValueError("Primary profile target/chain/sites differ from campaign input")
    conditions = profile.get("evaluation_conditions", [])
    if not isinstance(conditions, list):
        raise ValueError("evaluation_conditions must be a list")
    ids = set()
    for condition in conditions:
        if not isinstance(condition, dict) or set(condition) != {"id", "target", "pH", "quantity", "desired"}:
            raise ValueError("Invalid evaluation condition fields")
        cid, ph = condition["id"], condition["pH"]
        if not isinstance(cid, str) or not NAME.fullmatch(cid) or cid in ids:
            raise ValueError("Evaluation condition IDs must be unique safe identifiers")
        ids.add(cid)
        if condition["target"] not in names:
            raise ValueError("Evaluation condition references an unknown target")
        if ph is not None and (isinstance(ph, bool) or not isinstance(ph, (int, float)) or not math.isfinite(ph) or not 0 <= ph <= 14):
            raise ValueError("pH must be null (unspecified) or a finite value in [0,14]")
        if (condition["quantity"], condition["desired"]) not in {
            ("binding", "detected"), ("binding", "not_detected"), ("affinity", "measure")
        }:
            raise ValueError("Invalid requested assay quantity/outcome")
    return {"primary": primary["name"], "states": normalized,
            "profile_sha256": sha256(path), "profile_source": str(path.resolve()),
            "evaluation_conditions": conditions}
