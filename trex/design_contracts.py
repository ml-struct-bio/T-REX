"""Opt-in eligibility contracts, separate from structural success/SU."""
from __future__ import annotations
import os
from collections.abc import Mapping

AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
LENGTH_ENV = "TREX_BINDER_LENGTH_LIMITS"


def length_range(value, *, limits=(10, 250)):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(n) is not int for n in value)
            or not limits[0] <= value[0] <= value[1] <= limits[1]):
        raise ValueError(f"Binder length bounds must be integers within {limits}")
    return tuple(value)


def active_length_limits():
    raw = os.environ.get(LENGTH_ENV, "").strip()
    if not raw:
        return None
    try:
        return length_range([int(n) for n in raw.split(",")])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {LENGTH_ENV}; expected min,max within 10,250") from exc


def check_requested_lengths(value):
    limits = active_length_limits()
    return length_range(value, limits=limits) if limits else tuple(value)


def validate_submission_chains(chains: Mapping[str, str], *, limits=(10, 250)):
    """Check final submitted binder chains including linkers, NOT target chains."""
    length_range(limits)
    if not isinstance(chains, Mapping) or not chains:
        raise ValueError("Explicit submitted binder chains are required")
    for chain, sequence in chains.items():
        if (not isinstance(chain, str) or not chain or not isinstance(sequence, str)
                or not limits[0] <= len(sequence) <= limits[1] or set(sequence) - AA):
            raise ValueError(f"Invalid submitted binder chain {chain!r}; require canonical {limits} AA")
    return {chain: len(sequence) for chain, sequence in chains.items()}


SUBMISSION_CHAIN_LENGTH = (10, 250)


def check_generated_binder(sequence):
    """Opt-in format check of a generated binder (active when the campaign declares limits).

    Uses the submission eligibility bounds, not the campaign search domain:
    the search domain constrains requests (``check_requested_lengths``); an
    output outside it is recorded downstream, never silently dropped here.
    """
    limits = active_length_limits()
    if limits:
        validate_submission_chains({"binder": sequence}, limits=SUBMISSION_CHAIN_LENGTH)


def annotate_submission_eligibility(record):
    """Optional panel eligibility, independent of the frozen identity/SU code."""
    limits = active_length_limits()
    if limits is None:
        return record
    import json
    from dataclasses import replace
    from pathlib import Path
    from Bio.SeqUtils import seq1
    from .output_identity import chain_sequences, validate_output_chains
    bins = dict(record.bins)
    try:
        if bins.get("output_chain_identity") != "verified":
            raise ValueError("Submission eligibility requires verified target/binder identity")
        path = Path(record.artifacts["pdb_path"])
        mapping = validate_output_chains(json.loads(record.artifacts["output_chain_map"]), path)
        binder = mapping["binder_chain"]
        sequence = seq1("".join(chain_sequences(path)[binder]))
        # Eligibility is the submission rule (10-250), never the narrower
        # campaign search domain; domain conformance is recorded separately.
        bins["campaign_length_domain"] = "inside" if limits[0] <= len(sequence) <= limits[1] else "outside"
        validate_submission_chains({binder: sequence}, limits=SUBMISSION_CHAIN_LENGTH)
        bins["submission_length_eligible"] = "true"
        bins.pop("submission_length_error", None)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        bins["submission_length_eligible"] = "false"
        bins["submission_length_error"] = str(exc)
    return replace(record, bins=bins)
