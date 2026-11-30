"""Input bridge for the official ArcRefine CLI; no dispatch or qualification.

Keep scientific optimization in the pinned upstream runtime. In particular, do
not add a custom cross-species loss here. This bridge
checks identity and writes the upstream JSON shape. A parent reference still
requires the normal archive/snapshot validation at the caller.
"""
from __future__ import annotations

from pathlib import Path

from .af2_observation import file_sha256
from .identity import RecordRef, digest
from .observations.structure import read_chains, sequence


def validate_native_parameters(native_parameters: dict | None = None) -> dict:
    """Validate explicit upstream options without imposing T-REX numerical caps."""
    if native_parameters is not None and not isinstance(native_parameters, dict):
        raise ValueError("ArcRefine native_parameters must be an object")
    params = dict(native_parameters or {})
    allowed = {"carryover", "phase_steps", "recycling_steps", "sampling_steps", "num_samples"}
    if set(params) - allowed:
        raise ValueError("Only official ArcRefine optimization parameters are supported")
    if "carryover" in params and type(params["carryover"]) is not bool:
        raise ValueError("carryover must be boolean")
    for key in ("recycling_steps", "sampling_steps", "num_samples"):
        if key in params and (type(params[key]) is not int or params[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if "phase_steps" in params:
        steps = params["phase_steps"]
        if (not isinstance(steps, list) or len(steps) != 3
                or any(type(x) is not int or x < 1 for x in steps)):
            raise ValueError("phase_steps must contain three positive integers")
    return params


def build_input(*, parent_ref: RecordRef, parent_pdb: Path, parent_sha256: str,
                binder_chain: str, target_sequences: dict[str, str],
                use_target_msa: bool, seed: int, native_parameters: dict | None = None) -> dict:
    """Return official config plus identity provenance, without claiming success.

    Target templates are the selected parent's target chains. ArcRefine predicts
    the parent to initialize carried representations; this does NOT pin the
    binder coordinates or promise pose retention. Runtime defaults are owned by
    the pinned official package, not copied into another loss configuration here.
    """
    if not isinstance(parent_ref, RecordRef) or parent_ref.kind != "result":
        raise ValueError("ArcRefine requires an explicit parent result reference")
    path = Path(parent_pdb).resolve()
    if path.suffix.lower() != ".pdb" or file_sha256(path) != parent_sha256:
        raise ValueError("ArcRefine parent PDB identity changed")
    if not target_sequences or binder_chain in target_sequences:
        raise ValueError("Target and binder chains must be explicit and distinct")
    if type(use_target_msa) is not bool or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Target MSA choice and native seed must be explicit")
    chains = read_chains(path)
    if set(chains) != set(target_sequences) | {binder_chain}:
        raise ValueError("Parent chain inventory differs from the declared complex")
    for chain, expected in target_sequences.items():
        if sequence(chains[chain]) != expected:
            raise ValueError(f"Parent target sequence differs on chain {chain}")
    params = validate_native_parameters(native_parameters)
    config = {
        "name": "parent_" + digest(parent_ref.to_dict())[:16],
        "parent_sequence": sequence(chains[binder_chain]),
        "targets": [{"id": chain, "sequence": seq, "template_pdb": str(path),
                     "template_chain": chain, "use_msa": use_target_msa}
                    for chain, seq in target_sequences.items()],
        "seed": seed, **params,
    }
    return {"schema": "trex.arcrefine-input.v1", "official_config": config,
            "parent_ref": parent_ref.to_dict(), "parent_pdb_sha256": parent_sha256,
            "binder_chain": binder_chain, "target_sequences_sha256": digest(target_sequences),
            "scientific_scope": "single-target official ArcRefine; no joint human/mouse loss",
            "canonical_credit": "requires separate canonical evaluation of the child",
            "experimental_endpoints": "unmeasured"}
