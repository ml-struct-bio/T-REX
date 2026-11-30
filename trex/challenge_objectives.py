"""Shared, deterministic challenge proxies. No folding, affinity or SU claims.

Only explicit same-sequence/same-protocol states may contribute. LLM suggestions
do not implement new loss functions and pH is diagnostic-only in this version.
"""
from __future__ import annotations
import hashlib
import math
from .design_contracts import validate_submission_chains

VERSION = "trex.challenge-objective.v1"


def finite(value, low, high, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {name}: require finite [{low}, {high}]")
    return float(value)


def confidence_from_ipae(value, unit):
    """Bounded interface-confidence proxy, NOT a binding probability."""
    if unit == "angstrom":
        value = finite(value, 0, 31, "iPAE") / 31
    elif unit == "fraction_of_31_angstrom":
        value = finite(value, 0, 1, "iPAE")
    else:
        raise ValueError("iPAE unit must be explicit; refusing heuristic rescaling")
    return 1.0 - value


def paired_objective(sequence, states, *, required_states, weights=None,
                     epitope=None, liability=None, ph_diagnostic=None):
    """Worst-state confidence with optional precomputed, bounded proxies.

    Missing states/metrics give reward=None, never zero. Weights are operator
    policy, not a tunable candidate parameter or an empirical optimum. Use one
    frozen profile for comparisons; keep native metrics alongside this proxy.
    """
    validate_submission_chains({"binder": sequence})
    required = tuple(required_states)
    if not required or len(set(required)) != len(required):
        raise ValueError("Distinct required target states are mandatory")
    weights = dict(weights if weights is not None else
                   {"binding": 1.0, "epitope": 0.0, "liability": 0.0, "pH": 0.0})
    if set(weights) != {"binding", "epitope", "liability", "pH"}:
        raise ValueError("Unknown/missing challenge weight")
    weights = {k: finite(v, 0, 1, k) for k, v in weights.items()}
    if weights["pH"] != 0:
        raise ValueError("pH reward needs separate qualification; v1 is diagnostic-only")
    if weights["binding"] <= 0 or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("Weights must sum to one with a positive binding component")
    sha = hashlib.sha256(sequence.encode()).hexdigest()
    rows, protocols, missing = {}, set(), []
    for state in states:
        name = state["name"]
        if name not in required or name in rows:
            raise ValueError("Unexpected or duplicate target state")
        if state.get("sequence_sha256") != sha:
            raise ValueError("State evaluated a different binder sequence")
        if not state.get("target_sha256") or not state.get("protocol_id"):
            raise ValueError("Target identity and evaluation protocol are mandatory")
        protocols.add(state["protocol_id"])
        rows[name] = dict(state)
        if state.get("ipae") is None:
            missing.append(name + ":ipae")
        else:
            rows[name]["confidence_proxy"] = confidence_from_ipae(state["ipae"], state.get("ipae_unit"))
    if len(protocols) > 1:
        raise ValueError("Cannot pool different evaluation protocols into a paired reward")
    missing.extend(name for name in required if name not in rows)
    for key, value in (("epitope", epitope), ("liability", liability)):
        if value is not None:
            finite(value, 0, 1, key)
        elif weights[key] > 0:
            missing.append(key)
    components = {}
    if not missing:
        components = {"binding": min(rows[name]["confidence_proxy"] for name in required),
                      "epitope": epitope, "liability": liability}
    reward = None if missing else (weights["binding"] * components["binding"]
                                  + weights["epitope"] * (epitope or 0.0)
                                  - weights["liability"] * (liability or 0.0))
    return {"schema": VERSION, "status": "incomplete" if missing else "computed_proxy",
            "sequence_sha256": sha, "required_states": list(required), "states": rows,
            "weights": weights, "components": components, "reward": reward, "missing": missing,
            "pH_diagnostic": ph_diagnostic, "pH_reward_enabled": False,
            "experimental_affinity": "unmeasured", "experimental_cross_reactivity": "unmeasured",
            "experimental_pH_selectivity": "unmeasured", "canonical_SU_unchanged": True}
