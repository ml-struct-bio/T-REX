"""Explicit metric capabilities; profiles cannot invent evaluators or rewards."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    name: str
    record_key: str
    direction: str
    unit: str
    minimum: float
    maximum: float | None = None
    supported_conditions: tuple[str, ...] = ()

    def validate(self, value: object) -> float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{self.name}: expected a finite number")
        if value < self.minimum or (self.maximum is not None and value > self.maximum):
            raise ValueError(f"{self.name}: value outside its declared units/range")
        return float(value)

    def utility(self, value: float) -> float:
        return value if self.direction == "maximize" else -value


METRICS = {
    metric.name: metric
    for metric in (
        Metric("af2.ipae", "iPAE", "minimize", "fraction_of_31_angstrom", 0, 1),
        Metric("af2.iptm", "ipTM", "maximize", "fraction", 0, 1),
        Metric("af2.plddt", "pLDDT", "maximize", "confidence_0_100", 0, 100),
        Metric("af2.binder_rmsd", "binder_scRMSD", "minimize", "angstrom", 0),
        Metric("af2.strict_success", "__derived_strict_success__", "maximize", "binary_structural_gate", 0, 1),
        Metric("af2.near_miss", "__derived_near_miss__", "maximize", "binary_structural_near_miss", 0, 1),
    )
}


def metric_for(name: str) -> Metric:
    try:
        return METRICS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported metric {name!r}; register and test an evaluator first") from exc
