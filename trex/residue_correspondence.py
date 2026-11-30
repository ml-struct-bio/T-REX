"""Residue correspondence between structures by verified sequence only.

Controller-side, like ``af2_segment_numbering``: the evaluator revision pins
``af2_chain_identity`` (recorded by evaluator_runner_files), so this module only reads
its numbered-chain helpers. A hotspot named in one structure reaches a residue of another
only through an identical sequence (same ordinal) or a crop that occurs exactly once (its
offset); equal labels or a constant offset are never evidence. Anything else is an explicit
``UNRESOLVED_RESIDUE`` token, so a consumer reports the site as unresolved instead of
measuring another residue (and never falls back to the campaign token).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .af2_chain_identity import ChainIdentityError

UNRESOLVED_RESIDUE = "unresolved:"


def report_input_path(report: dict[str, Any], report_dir: Path) -> Path:
    """The AF2 report's input structure; relative to the report directory (as ``af2_chain_identity``)."""
    source_name = str(report.get("input_pdb") or "")
    if not source_name:
        raise ChainIdentityError("AF2 report has no input structure")
    source = Path(source_name)
    return source if source.is_absolute() else report_dir / source


def residue_correspondence(source, destination) -> dict[str, str]:
    """Author labels of one chain's residues -> the labels of the same residues in another chain.

    Both are ordered (residue name, author label) rows. An identical sequence corresponds by
    ordinal; a destination that is a crop corresponds at its offset when it occurs exactly once
    in the source. Anything else raises ChainIdentityError.
    """
    names = tuple(name for name, _ in source)
    crop = tuple(name for name, _ in destination)
    if not crop:
        raise ChainIdentityError("Empty destination chain")
    starts = [0] if names == crop else [
        start for start in range(len(names) - len(crop) + 1) if names[start:start + len(crop)] == crop]
    if len(starts) != 1:
        raise ChainIdentityError("No unique sequence correspondence between the chains")
    return {source[starts[0] + i][1]: label for i, (_, label) in enumerate(destination)}


def translate_residue_tokens(tokens, source, destination, destination_chains) -> tuple[str, ...]:
    """Residue tokens (``A39``) of one structure named in another, or ``UNRESOLVED_RESIDUE`` + token.

    ``source`` and ``destination`` are ``af2_chain_identity._numbered_chain_residues`` maps. A
    token's chain is the destination chain of the same ID when its sequence corresponds, else
    the one destination chain whose sequence corresponds (a renamed chain); its label goes
    through ``residue_correspondence``. An absent residue, an unmatched or ambiguous chain, or a
    residue outside a crop stays unresolved.
    """
    out = []
    for token in tokens:
        chain, label = str(token)[:1], str(token)[1:]
        rows = source.get(chain) or ()
        maps = {}
        for candidate in destination_chains:
            if candidate in destination:
                try:
                    maps[candidate] = residue_correspondence(rows, destination[candidate])
                except ChainIdentityError:
                    continue
        chosen = [chain] if chain in maps else list(maps)
        mapped = maps[chosen[0]].get(label) if len(chosen) == 1 else None
        out.append(f"{chosen[0]}{mapped}" if mapped is not None else f"{UNRESOLVED_RESIDUE}{token}")
    return tuple(out)
