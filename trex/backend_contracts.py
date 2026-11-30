"""Shared input capabilities and qualification receipts for optional backends."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

REQUIRED_CHECKS = ("native_execution", "input_mapping", "output_identity",
                   "archive_replay", "cost_accounting", "llm_evidence")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate_target_support(support):
    if not support:
        return
    if set(support) != {"min_chains", "max_chains", "conditioning", "hotspots", "forbidden_surfaces"}:
        raise ValueError("Target support must declare chains, conditioning, hotspots and forbidden surfaces")
    lo, hi = support["min_chains"], support["max_chains"]
    if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi:
        raise ValueError("Invalid supported target chain count")
    if support["conditioning"] not in {"structure", "sequence"}:
        raise ValueError("Unknown target conditioning")
    if support["hotspots"] not in {"required", "optional", "unsupported", "not_conditioned"}:
        raise ValueError("Unknown hotspot policy")
    if type(support["forbidden_surfaces"]) is not bool:
        raise ValueError("forbidden_surfaces support must be boolean")


def check_target_support(context, support):
    validate_target_support(support)
    if not support:
        return
    chains = context.target.chain_ids
    if len(set(chains)) != len(chains) or not support["min_chains"] <= len(chains) <= support["max_chains"]:
        raise ValueError("Unsupported target chain count")
    policy = support["hotspots"]
    if policy == "required" and not context.target.hotspots:
        raise ValueError("This method requires explicit hotspots")
    if policy == "unsupported" and context.target.hotspots:
        raise ValueError("This method does not support supplied hotspots")
    if context.target.forbidden_surfaces and not support["forbidden_surfaces"]:
        raise ValueError("This method does not support forbidden surfaces")
    # not_conditioned is for sequence evaluators; the manifest explicitly records it.


def qualification_checks(role):
    return (*REQUIRED_CHECKS, *(("canonical_followup",) if role != "refilter" else ()))


def verify_qualification(path, family, identity, role):
    receipt = json.loads(Path(path).read_text())
    if (receipt.get("schema") != "trex.backend-qualification.v1"
            or receipt.get("status") != "passed" or receipt.get("family") != family
            or receipt.get("identity_sha256") != digest(identity)):
        raise ValueError("GPU qualification does not match this plugin/runtime/protocol")
    checks = receipt.get("checks", {})
    if any(checks.get(key) is not True for key in qualification_checks(role)):
        raise ValueError("GPU qualification is missing required workflow checks")
    evidence = receipt.get("evidence_files")
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("GPU qualification requires retained evidence artifacts")
    for name, expected in evidence.items():
        if not Path(name).is_absolute() or file_hash(name) != expected:
            raise ValueError("GPU qualification evidence changed or is missing")
    return {"receipt": str(Path(path).resolve()), "receipt_sha256": file_hash(path),
            "identity_sha256": receipt["identity_sha256"]}


def receipt_from_environment(name):
    path = os.environ.get(name, "")
    if not path or not Path(path).is_absolute():
        raise ValueError("Set an absolute GPU qualification receipt in " + name)
    return Path(path)

