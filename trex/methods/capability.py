"""Capability record and parameter checks shared by native adapters and the registry."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Literal, Tuple, Union


Availability = Literal[
    "available", "degraded", "unavailable", "legacy_archive_only"
]
FamilyRole = Literal["generator", "refilter", "seq_redesign"]


ParamRange = Union[Tuple[float, float], list]


@dataclass(frozen=True)
class Capability:
    family: str
    default_operator_id: str
    default_lane_id: str
    default_cost_class: Literal["low", "diagnostic", "standard", "extended"] | None
    runtime_bucket_id: str | None  # None if backend has not been preflighted
    availability: Availability
    notes: str = ""
    # Optional preflight callable; returns (ok: bool, message: str).
    # Not invoked at registration; operator runs it once per run.
    preflight: Callable[[], tuple[bool, str]] | None = None
    # Allowed numeric ranges and categorical settings for each family.
    allowed_params: dict[str, ParamRange] = field(default_factory=dict)
    # Registry metadata supplies prompt roles and deterministic feasibility checks.
    # Diagnostic-only outputs require standardized evaluation before qualification.
    role: FamilyRole = "generator"
    requires_parent_pdb: bool = False
    outputs_diagnostic_only: bool = False
    # Counts remain integral even when range endpoints are floats.
    integer_params: frozenset[str] = field(default_factory=frozenset)


def _numeric_param_value(capability: Capability, key: str, value: object) -> int | float:
    if isinstance(value, bool):
        raise ValueError(f"non_numeric:{key}={value}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"non_numeric:{key}={value}") from None
    if not math.isfinite(number):
        raise ValueError(f"non_finite:{key}={value}")
    if key in capability.integer_params:
        if not number.is_integer():
            raise ValueError(f"non_integer:{key}={value}")
        return int(number)
    return number


def normalize_category(value: object, choices: list):
    """Return the declared choice, including its type, without numeric rounding."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Value {value!r} is not a declared choice: {choices!r}")
    for choice in choices:
        # Python considers True == 1; native boolean and integer switches do not.
        if value == choice and isinstance(value, bool) == isinstance(choice, bool):
            return choice
    raise ValueError(f"Value {value!r} is not a declared choice: {choices!r}")


def _allowed_category(value: object, choices: list) -> bool:
    try:
        normalize_category(value, choices)
    except ValueError:
        return False
    return True
