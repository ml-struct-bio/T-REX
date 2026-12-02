"""How sure the run is about each method family's SU per GPU-hour (LLM view; no execution authority).

One row per enabled family from the family route accounting of the evidence:

- ``route_gpu_h``: native generation plus canonical evaluation GPU-h recorded for the family;
- ``su``: SU owned by the family's launches; ``su_per_gpu_h``: their ratio;
- ``su_per_gpu_h_90``: a two-sided 90% interval for that rate, treating the SU count as Poisson
  over the recorded GPU-h (exact Garwood bounds);
- ``evidence``: ``unexplored`` (less than ``PROBE_FLOOR_GPU_H`` recorded), ``measured`` (at least one SU),
  ``inconclusive`` (no SU yet, but the interval still reaches the best family's lower bound),
  ``below_best`` (the interval's upper bound is below the best family's lower bound), or ``unknown``.

Example: 0 SU over 0.06 GPU-h gives 0 to 50 SU per GPU-h (unexplored); 4 SU over 7.65 GPU-h gives
0.18 to 1.2. The best family is the measured one with the highest lower bound.
"""
from __future__ import annotations

import math

#: Recorded GPU-h below which a family counts as not yet explored.
PROBE_FLOOR_GPU_H = 0.1
#: Two-sided coverage of the SU-rate interval.
INTERVAL = 0.90


def _poisson_cdf(k: int, mean: float) -> float:
    """P(X <= k) for X ~ Poisson(mean)."""
    if mean <= 0:
        return 1.0
    term = math.exp(-mean)
    total = term
    for i in range(1, k + 1):
        term *= mean / i
        total += term
    return min(1.0, total)


def _solve(target, k, *, lower: bool) -> float:
    """Mean m with P(X <= k; m) = target (upper bound) or P(X <= k - 1; m) = target (lower bound)."""
    count = k - 1 if lower else k
    lo, hi = 0.0, max(10.0, 4.0 * (k + 10))
    for _ in range(200):
        mid = (lo + hi) / 2
        if _poisson_cdf(count, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def poisson_interval(k: int, level: float = INTERVAL) -> tuple[float, float]:
    """Exact two-sided interval for a Poisson mean after observing ``k`` events."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("Event count must be a nonnegative integer")
    alpha = (1 - level) / 2
    upper = _solve(alpha, k, lower=False)
    lower = 0.0 if k == 0 else _solve(1 - alpha, k, lower=True)
    return lower, upper


def _gpu_h(entry) -> float | None:
    parts = [entry.get("native_gpu_h"), entry.get("canonical_evaluation_gpu_h")]
    if any(isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in parts if p is not None):
        return None
    return float(sum(p for p in parts if p is not None))


def compare(accounting: dict, enabled_families=()) -> dict:
    """Comparison rows for every family in ``accounting`` (``route_views.family_accounting``) and every
    enabled family; families never launched have 0 GPU-h."""
    rows = {}
    for family in sorted(set(accounting or {}) | set(enabled_families or ())):
        entry = (accounting or {}).get(family) or {}
        gpu_h = _gpu_h(entry) if isinstance(entry, dict) else None
        su = entry.get("owned_su") if isinstance(entry, dict) else None
        row = {"route_gpu_h": None if gpu_h is None else round(gpu_h, 4), "su": su}
        if gpu_h is not None and gpu_h > 0 and isinstance(su, int) and not isinstance(su, bool) and su >= 0:
            lo, hi = poisson_interval(su)
            row["su_per_gpu_h"] = round(su / gpu_h, 3)
            row["su_per_gpu_h_90"] = [round(lo / gpu_h, 3), round(hi / gpu_h, 3)]
        rows[family] = row
    measured = {f: r for f, r in rows.items()
                if r.get("su") and r.get("route_gpu_h") is not None and r["route_gpu_h"] >= PROBE_FLOOR_GPU_H}
    best = max(measured, key=lambda f: (measured[f]["su_per_gpu_h_90"][0], f), default=None)
    best_lower = measured[best]["su_per_gpu_h_90"][0] if best else None
    for family, row in rows.items():
        gpu_h = row["route_gpu_h"]
        if gpu_h is None or row["su"] is None and gpu_h >= PROBE_FLOOR_GPU_H:
            row["evidence"] = "unknown"
        elif gpu_h < PROBE_FLOOR_GPU_H:
            row["evidence"] = "unexplored"
        elif best_lower is not None and row["su_per_gpu_h_90"][1] < best_lower:
            row["evidence"] = "below_best"
        elif row["su"]:
            row["evidence"] = "measured"
        else:
            row["evidence"] = "inconclusive"
    return {"probe_floor_gpu_h": PROBE_FLOOR_GPU_H, "interval": INTERVAL, "best_family": best,
            "best_su_per_gpu_h_lower": best_lower, "families": rows}
