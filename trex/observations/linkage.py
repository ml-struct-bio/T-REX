"""``energy_decomposition`` observation: expose Proton decomposition receipts (no new science).

``interface_linkage_diagnostic``: on the same backbone, token assignment
and Potts tables, the selective conditional gap splits into self-field,
binder-neighbour and target-neighbour couplings. The native Proton receipt
already stores the split (``interface_linkage_diagnostic`` plus flat ``S_self``,
``S_binder_neighbors``, ``S_target_neighbors``). This module only reads the
hash-bound receipt and checks that the parts sum to ``selective_energy``. It is
a model-internal diagnostic: never binding energy, a gate, a score or a pH call.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..af2_observation import file_sha256
from .structure import finite

PARTS = (("S_self", "self"), ("S_binder_neighbors", "binder_neighbors"), ("S_target_neighbors", "target_neighbors"))


def read_decomposition(path, sha256: str, *, design_key: str, tolerance: float) -> dict:
    path = Path(path)
    if file_sha256(path) != sha256:
        raise ValueError("Proton arm receipt changed")
    receipt = json.loads(path.read_text())
    if receipt.get("design_key") != design_key:
        raise ValueError("Proton receipt belongs to another arm")
    if receipt.get("status") != "complete":
        raise ValueError(f"Proton arm status is {receipt.get('status')!r}, not complete")
    nested = receipt.get("interface_linkage_diagnostic") or {}
    values = {}
    for flat, part in PARTS:
        value = receipt.get(flat, nested.get(part))
        if not finite(value):
            raise ValueError(f"Decomposition part {flat} is missing or nonfinite")
        values[flat] = float(value)
    selective = receipt.get("selective_energy")
    if not finite(selective):
        raise ValueError("selective_energy missing or nonfinite")
    residual = sum(values.values()) - float(selective)
    if abs(residual) > tolerance:
        raise ValueError(f"Decomposition does not sum to selective_energy (residual {residual:.3g})")
    return {"design_key": design_key, "comparison_group_id": receipt.get("comparison_group_id"),
            "selective_energy": float(selective), **values, "sum_residual": residual,
            "per_center": receipt.get("per_center"), "final_potts_energy": receipt.get(
                "final_potts_energy", receipt.get("whole_system_H")),
            "receipt": {"path": str(path), "sha256": sha256},
            "interpretation": "conditional_model_preference_decomposition_not_binding_energy",
            "phenotype": "unmeasured"}
