"""Test-only ``mutation_receipt``: the admissible-only form of ``canonical_edit_receipt`` used
by the Proton contract tests and fixtures."""
from __future__ import annotations

from trex.proton.contracts import canonical_edit_receipt


def mutation_receipt(parent: str, child: str, centers: dict[int, str],
                     designable: list[int], *, cap: int = 20) -> dict:
    """Admissible-only receipt (raises for an over-cap output); unchanged keys."""
    receipt = canonical_edit_receipt(parent, child, centers, designable, cap=cap)
    if receipt.pop("canonical_edit_cap_exceeded"):
        raise ValueError("Canonical output exceeds mask or center-inclusive mutation cap")
    return receipt
