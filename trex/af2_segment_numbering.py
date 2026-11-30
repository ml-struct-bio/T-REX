"""Controller-side target-residue map for identical subunits.

``af2_chain_identity.resolve_target_residue_numbering`` refuses a sequence-only
map when target subunits are identical (homotrimer). The canonical AF2 runner
already proves the export order: ``restore_output_chain_boundaries`` writes the
physical segments in the requested target/binder order and records their lengths
in ``metric_scope.physical_export_lengths``. With that proof, the i-th predicted
target chain is the i-th source target chain.

This module is deliberately separate from the AF2 runner files (whose content
hashes define the frozen evaluator revision). It only reads existing reports and
structures; it never runs a predictor and never guesses without the proof.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .af2_chain_identity import ChainIdentityError, _numbered_chain_residues


def segment_order_numbering(report: dict[str, Any], predicted_pdb: Path, *, report_dir: Path,
                            chain_map: dict[str, Any]) -> dict[str, str]:
    """Author label -> AF2 label map from the runner's recorded segment order, or raise."""
    lengths = (report.get("metric_scope") or {}).get("physical_export_lengths")
    targets = [item.strip() for item in str(report.get("target_chain") or "").split(",") if item.strip()]
    predicted_targets = list(chain_map.get("target_chains") or [])
    binder = chain_map.get("binder_chain")
    if (not isinstance(lengths, list) or len(targets) < 2 or len(lengths) != len(targets) + 1
            or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in lengths)
            or len(predicted_targets) != len(targets)):
        raise ChainIdentityError("No runner segment-order proof for identical target subunits")
    source = Path(str(report.get("input_pdb") or ""))
    if not str(source) or str(source) == ".":
        raise ChainIdentityError("AF2 report has no input structure")
    if not source.is_absolute():
        source = report_dir / source
    original = _numbered_chain_residues(source)
    predicted = _numbered_chain_residues(Path(predicted_pdb))
    if list(predicted) != [*predicted_targets, binder]:
        raise ChainIdentityError("Prediction chain order differs from the recorded target/binder segments")
    numbering: dict[str, str] = {}
    for source_chain, prediction_chain, length in zip(targets, predicted_targets, lengths):
        before, after = original.get(source_chain), predicted.get(prediction_chain)
        if (before is None or after is None or len(before) != length or len(after) != length
                or [name for name, _ in before] != [name for name, _ in after]):
            raise ChainIdentityError("Segment length/sequence differs from the runner segment-order proof")
        for (_, label), (_, mapped) in zip(before, after):
            numbering[f"{source_chain}{label}"] = f"{prediction_chain}{mapped}"
    if binder not in predicted or len(predicted[binder]) != lengths[-1]:
        raise ChainIdentityError("Binder segment differs from the runner segment-order proof")
    return numbering
