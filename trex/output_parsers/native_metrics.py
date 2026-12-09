"""Native metric namespaces and explicit unit adapters.

Canonical L/strict names (``pLDDT`` 0-100, ``iPAE`` normalized, ``binder_scRMSD`` Å,
``iptm``, or ``ipTM`` outside the canonical observation profiles, 0-1) belong to the
canonical evaluator only. A
generator's own measurement with the same meaning keeps an explicit native prefix
so it can never be read as the canonical value:

==================  ==========================  ==========================================
family              native prefix               where written
==================  ==========================  ==========================================
complexa_*          ``complexa_native_``        trex/output_parsers/complexa.py
bindcraft2          ``bindcraft2_native_``      plugins/trex-bindcraft2 parser
pxdesign, rfdiffusion3, esmfold2_design, …     ``<family>_`` (enforced by trex.methods.adapters)
==================  ==========================  ==========================================

All profiles write the same explicit native diagnostic keys. Diagnostic reads use
those exact carriers, already-prefixed plugin metrics, or an explicitly requested
canonical AF2 refilter ipTM field. Scientific evaluator protocols remain separate
from this storage contract.

Units are declared, never inferred from magnitude: only an adapter for a backend whose
raw pLDDT is on a 0-1 scale multiplies it by 100, and it does so explicitly.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

COMPLEXA_FAMILIES = frozenset({"complexa_beam", "complexa_best_of_n",
                               "complexa_fk_steering", "complexa_mcts"})

_BUILTIN_PREFIXES = {"bindcraft2": "bindcraft2_native_"}

# Complexa's af2folding ``con`` / ``i_con`` are ColabDesign contact losses
# (lower = more contacts). Their semantic axes and storage keys both say loss.
CONTACT_LOSS_AXES = ("contact_loss", "interface_contact_loss")
COMPLEXA_DIAGNOSTIC_AXES = ("ipTM", "min_ipae", "avg_ipsae", "max_ipsae", *CONTACT_LOSS_AXES, "fape")

# Axis -> namespaced native key in every profile, e.g. ipTM -> complexa_native_ipTM.
COMPLEXA_DIAGNOSTIC_KEYS = {axis: f"complexa_native_{axis}" for axis in COMPLEXA_DIAGNOSTIC_AXES}

# Canonical evaluator names. A native writer must never emit these keys
# (Complexa's ``native_af2`` trusted-AF2 path is the documented exception; see complexa.py).
CANONICAL_METRIC_KEYS = frozenset({"pLDDT", "iPAE", "binder_scRMSD", "iptm", "ipTM"})


def native_prefix(family: str) -> str | None:
    """Explicit native namespace for one backend family, or None if unknown."""
    if family in COMPLEXA_FAMILIES:
        return "complexa_native_"
    if family in _BUILTIN_PREFIXES:
        return _BUILTIN_PREFIXES[family]
    if family in {"structure_refilter", ""}:
        return None
    from ..backend_extensions import is_design_redesign
    if is_design_redesign(family):
        return None
    # Operator plugins (trex.methods.adapters) require <family>_ keys.
    return f"{family}_"


def is_native_metric_key(family: str, key: str) -> bool:
    prefix = native_prefix(family)
    return bool(prefix) and key.startswith(prefix)


def _diagnostic_keys(family: str) -> Mapping[str, str]:
    if family in COMPLEXA_FAMILIES:
        return COMPLEXA_DIAGNOSTIC_KEYS
    return {}


def native_diagnostic_key(family: str, axis: str) -> str | None:
    """Namespaced record key that carries ``axis`` for ``family`` (None if none)."""
    return _diagnostic_keys(family).get(axis)


def native_diagnostic_value(record: Any, axis: str) -> float | None:
    """Read an exact current diagnostic carrier without renaming stored metrics.

    Semantic Complexa axes use their declared native keys. Other
    plugin metrics may be requested by their complete native-prefixed key.
    AF2 refilter ``iptm`` and ``ipTM`` (refolds outside the canonical profiles) remain distinct
    scientific measurements; each is read only when that exact axis is requested.
    Callers retain their own finiteness rules.
    """
    metrics = record.metrics
    family = record.method_family
    key = native_diagnostic_key(family, axis)
    if key is not None:
        return metrics.get(key)
    if is_native_metric_key(family, axis):
        return metrics.get(axis)
    if family == "structure_refilter" and axis in {"iptm", "ipTM"}:
        return metrics.get(axis)
    return None


def namespaced_diagnostics(family: str, values: Mapping[str, float | None]) -> dict[str, float]:
    """Map axis-named native values to their namespaced keys (missing stays missing)."""
    keys = _diagnostic_keys(family)
    out = {}
    for axis, value in values.items():
        if value is None:
            continue
        key = keys.get(axis)
        if key is None:
            raise ValueError(f"No native namespace for {family}:{axis}")
        out[key] = value
    return out


def diagnostic_write_keys(family: str) -> Mapping[str, str]:
    """The single current axis -> native record key mapping for a family."""
    return _diagnostic_keys(family)


def native_diagnostics(family: str, values: Mapping[str, float | None]) -> dict[str, float]:
    """Write current native keys in every profile; missing values stay missing."""
    return namespaced_diagnostics(family, values)


# ---------------------------------------------------------------------------
# Units: declared per backend output, never inferred from magnitude.
# ---------------------------------------------------------------------------

FRACTION = "fraction_0_1"
PERCENT = "percent_0_100"

# Declared units of native pLDDT-like confidence columns.
NATIVE_PLDDT_UNITS = {
    "bindcraft2": FRACTION,    # BC2 pLDDT columns (documented 0-1)
    "complexa": FRACTION,      # af2folding_plddt_log (0-1)
}


class NativeUnitError(ValueError):
    """A native value violates its declared unit; the value is not converted."""


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def plddt_percent(value: Any, *, declared_unit: str, tolerance: float = 1e-6) -> float | None:
    """Convert a native pLDDT with an explicitly declared unit to 0-100.

    Missing/non-finite input stays missing (None). A value outside its declared
    unit range raises :class:`NativeUnitError` instead of being re-scaled.
    """
    number = _finite(value)
    if number is None:
        return None
    if declared_unit == FRACTION:
        if not -tolerance <= number <= 1 + tolerance:
            raise NativeUnitError(f"pLDDT {number!r} outside declared {FRACTION}")
        return number * 100.0
    if declared_unit == PERCENT:
        if not -tolerance <= number <= 100 + tolerance:
            raise NativeUnitError(f"pLDDT {number!r} outside declared {PERCENT}")
        return number
    raise NativeUnitError(f"Undeclared pLDDT unit {declared_unit!r}")


__all__ = [
    "CANONICAL_METRIC_KEYS",
    "COMPLEXA_DIAGNOSTIC_AXES", "COMPLEXA_DIAGNOSTIC_KEYS", "CONTACT_LOSS_AXES",
    "COMPLEXA_FAMILIES", "FRACTION", "NATIVE_PLDDT_UNITS", "NativeUnitError", "PERCENT",
    "diagnostic_write_keys", "is_native_metric_key", "namespaced_diagnostics",
    "native_diagnostic_key", "native_diagnostic_value", "native_diagnostics",
    "native_prefix", "plddt_percent",
]
