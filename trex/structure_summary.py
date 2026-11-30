"""Deterministic structure summary of one archived canonical-L result (a lookup kind).

The Planner or Supervisor may ask for it by exact result ref (``needs_structure_summaries``),
for example to see whether a confident call rests on a real interface or on a prediction
artifact. Everything is read from what the canonical L evaluation archived:

* the AF2 confidence file (PAE matrix, per-residue pLDDT, predicted CA coordinates, target
  length), whose sha256 must equal the one on the result record;
* the record's own site and geometry bins, copied as they are (heavy-atom hotspot distances
  over the configured cleft and its symmetry images; geometry-review overlap counts).

Derived statistics are rounded to 1e-3. No GPU, no native change, no new threshold: nothing
here feeds a strict axis, near-miss, selector or SU count.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

PROFILE = "structure_summary_v2"
REQUEST_KEY = "needs_structure_summaries"
RESULT_KEY = "context_structure_summaries"
#: Interface residues: binder and target residues with a CA-CA distance below this (A).
INTERFACE_CA_A = 8.0
#: Record bins copied unchanged (the canonical L parser and the geometry review own them).
#: Site distances/cleft are keyed by the design's own tokens; af2_site_hotspot_map gives the
#: campaign -> design token correspondence when a design target is renumbered.
RECORD_BINS = ("canonical_evaluation_class", "af2_site_status", "af2_site_distances_A", "af2_site_cleft_engaged",
               "af2_site_hotspot_map", "af2_contact_ipae", "geometry_status", "geometry_protomers_contacted",
               "geometry_overlap_pairs_below_severe")
MEANING = ("Controller summary of this result's archived AF2 output (PAE in A, pLDDT 0-100): inter-chain PAE "
           "quantiles in both directions and their asymmetry, CA-based interface size (CA-CA < 8 A) and per-chain "
           "engagement, interface pLDDT, and the record's own site/geometry bins. "
           "Diagnostic only: not a strict axis, not SU, not a measurement of binding.")


def _stats(values) -> dict | None:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return None
    p10, p50, p90 = np.quantile(v, [0.1, 0.5, 0.9])
    return {"p10": round(float(p10), 3), "median": round(float(p50), 3), "p90": round(float(p90), 3),
            "mean": round(float(v.mean()), 3), "n": int(v.size)}


def _chains(artifacts) -> tuple[list[str], str | None]:
    raw = artifacts.get("af2_prediction_chains")
    try:
        chains = json.loads(raw) if isinstance(raw, str) else (raw or {})
        return list(chains.get("target_chains") or []), chains.get("binder_chain")
    except (TypeError, ValueError):
        return [], None


def _target_chain_labels(artifacts, target_length):
    """Chain of each target position from the archived metric reference, when it maps exactly."""
    targets, binder = _chains(artifacts)
    reference = artifacts.get("af2_metric_reference_pdb")
    if not targets or not binder or not reference or not Path(reference).is_file():
        return None
    try:
        from .af2_observation import ca_reference
        _, mapping = ca_reference(Path(reference), ",".join(targets), binder)
    except (ValueError, OSError, ImportError):
        return None
    labels = [m["chain"] for m in mapping if m["role"] == "target"]
    return labels if len(labels) == target_length else None


def summarize(row: dict) -> dict:
    """The summary of one result row (a snapshot row: bins, metrics and artifacts)."""
    artifacts = row.get("artifacts") or {}
    path, expected = artifacts.get("af2_confidence_file"), artifacts.get("af2_confidence_sha256")
    if not path or not expected:
        raise ValueError("This result has no archived AF2 confidence file (canonical L rows have one)")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("The archived AF2 confidence file differs from the one recorded on the result")
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        pae = np.asarray(saved["pae_A"], dtype=np.float64)
        plddt = np.asarray(saved["plddt_0_1"], dtype=np.float64) * 100.0
        ca = np.asarray(saved["prediction_CA"], dtype=np.float64)
        target_length = int(saved["target_length"])
        native = {k: round(float(saved[k]), 3) for k in ("native_iptm", "native_ptm") if k in saved.files}
    n = pae.shape[0] if pae.ndim == 2 else 0
    if (pae.shape != (n, n) or plddt.shape != (n,) or ca.shape != (n, 3) or not 0 < target_length < n
            or not (np.isfinite(pae).all() and np.isfinite(plddt).all() and np.isfinite(ca).all())):
        raise ValueError("The archived AF2 confidence arrays are not a complete binder-target prediction")
    t = target_length
    binder_to_target, target_to_binder = pae[t:, :t], pae[:t, t:]
    distances = np.linalg.norm(ca[t:, None, :] - ca[None, :t, :], axis=-1)  # binder x target
    contact = distances < INTERFACE_CA_A
    binder_iface, target_iface = contact.any(axis=1), contact.any(axis=0)
    from .af2_observation import contact_region_ipae
    pae_view = {"binder_to_target_A": _stats(binder_to_target), "target_to_binder_A": _stats(target_to_binder),
                "asymmetry_mean_A": round(abs(float(binder_to_target.mean()) - float(target_to_binder.mean())), 3),
                "interface_pairs_A": _stats(np.concatenate([binder_to_target[contact], target_to_binder.T[contact]]))
                if contact.any() else None,
                "contact_region_ipae": (round(value, 3) if (value := contact_region_ipae(
                    {"pae_A": pae, "target_length": t})) is not None else None)}
    interface = {"binder_residues": int(binder_iface.sum()), "binder_length": int(n - t),
                 "target_residues": int(target_iface.sum()), "ca_pairs": int(contact.sum()),
                 "binder_interface_plddt": _stats(plddt[t:][binder_iface]),
                 "binder_plddt": _stats(plddt[t:]),
                 "target_interface_plddt": _stats(plddt[:t][target_iface])}
    labels = _target_chain_labels(artifacts, t)
    if labels is not None:
        per_chain = {}
        for chain, engaged in zip(labels, target_iface):
            per_chain[chain] = per_chain.get(chain, 0) + int(engaged)
        interface["target_residues_by_chain"] = per_chain
    bins = row.get("bins") or {}
    return {"profile": PROFILE, "pae": pae_view, "interface": interface,
            **({"native_confidence": native} if native else {}),
            "record_bins": {k: bins[k] for k in RECORD_BINS if k in bins},
            "source": {"af2_confidence_sha256": expected},
            "meaning": MEANING}


__all__ = ["INTERFACE_CA_A", "PROFILE", "REQUEST_KEY", "RESULT_KEY", "summarize"]
