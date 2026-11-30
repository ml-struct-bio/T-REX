"""Transient scientific inputs for shared decision-context helpers.

These calculations are not archive records, LLM fields or a second accounting
owner. The evidence assembly passes them explicitly to the shared helpers.
"""
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class FamilySignals:
    strict_yield: int = 0
    near_miss_yield: int = 0
    cumulative_gpu_h: float = 0.0
    strict_yield_su: int = 0
    su_per_gpu_h: float | None = None
    su_per_gpu_h_recent: float | None = None
    near_miss_yield_recent: int = 0
    chained_strict_yield_su: int = 0
    chained_su_per_gpu_h: float | None = None
    chained_strict_yield_su_recent: int = 0
    chained_su_per_gpu_h_recent: float | None = None
    timeouts: int = 0


@dataclass(frozen=True)
class SignalContext:
    """Read-only local view; never serialized, archived or passed to the LLM."""
    summary: Any
    family_signals: Mapping[str, FamilySignals]

    def __getattr__(self, name):
        return getattr(self.summary, name)
