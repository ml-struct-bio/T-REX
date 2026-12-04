"""How sure the run is about each method family's SU per GPU-hour (LLM view; no execution authority).

One row per enabled family from the family route accounting of the evidence:

- ``route_gpu_h``: native generation plus canonical evaluation GPU-h recorded for the family;
- ``evaluated``: its designs with a canonical evaluation row; ``strict``: its canonical strict rows;
- ``su``: SU owned by the family's launches; ``su_per_gpu_h``: SU over ``route_gpu_h``;
- ``su_per_gpu_h_90``: a two-sided 90% interval for that rate, treating the SU count as Poisson
  over the recorded GPU-h (exact Garwood bounds);
- ``evidence``: ``below_best`` (the interval's upper bound is below the best family's lower bound),
  ``measured`` (at least one SU), ``not_ruled_out`` (no SU, but the run's data cannot rule out a rate at
  or above the best family's lower bound, including a family never launched), or ``unknown``
  (the recorded GPU-h or SU is missing).

The best family is the family with at least one SU and at least ``BEST_MIN_GPU_H`` recorded whose
interval has the highest lower bound.

Example: 0 SU from 16 evaluated designs over 0.11 GPU-h gives 0 to 27 SU per GPU-h; with a best
family at 25 SU over 9.29 GPU-h (lower bound 1.87) it is ``not_ruled_out``. 0 SU over 40 GPU-h
(upper bound 0.075) is ``below_best``.
"""
from __future__ import annotations

import math

#: Recorded GPU-h a family needs before it can be the best family (the comparison reference).
BEST_MIN_GPU_H = 0.1
#: Two-sided coverage of the SU-rate interval.
INTERVAL = 0.90


def _poisson_cdf(k: int, mean: float) -> float:
    """P(X <= k) for X ~ Poisson(mean)."""
    if mean <= 0:
        return 1.0
    # Each term in log space: exp(-mean) alone underflows to 0 above a mean of about 745.
    return min(1.0, sum(math.exp(i * math.log(mean) - mean - math.lgamma(i + 1)) for i in range(k + 1)))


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
    if any(p is None for p in parts) or any(isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in parts if p is not None):
        return None
    return float(sum(p for p in parts if p is not None))


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def compare(accounting: dict, enabled_families=(), available=True) -> dict:
    """Comparison rows for every family in ``accounting`` (``route_views.family_accounting``) and every
    enabled family; families never launched have 0 GPU-h, 0 evaluated designs and 0 SU, unknown when the
    route ledger is unavailable (``available`` false)."""
    rows = {}
    for family in sorted(set(accounting or {}) | set(enabled_families or ())):
        entry = (accounting or {}).get(family)
        if entry is None and available:
            gpu_h, evaluated, strict, su = 0.0, 0, 0, 0
        elif isinstance(entry, dict):
            gpu_h = _gpu_h(entry)
            evaluated, strict, su = (_count(entry.get(key)) for key in ("canonical_L_evaluated", "strict_rows", "owned_su"))
            if evaluated is not None and entry.get("inline_evaluated"):
                # Complexa finals judged by Complexa's own AF2 check count as evaluated designs.
                evaluated += _count(entry["inline_evaluated"]) or 0
        else:
            gpu_h = evaluated = strict = su = None
        row = {"route_gpu_h": None if gpu_h is None else round(gpu_h, 4), "evaluated": evaluated, "strict": strict, "su": su}
        if gpu_h is not None and gpu_h > 0 and su is not None:
            lo, hi = poisson_interval(su)
            row["su_per_gpu_h"] = round(su / gpu_h, 3)
            row["su_per_gpu_h_90"] = [round(lo / gpu_h, 3), round(hi / gpu_h, 3)]
        rows[family] = row
    measured = {f: r for f, r in rows.items()
                if r["su"] and r["route_gpu_h"] is not None and r["route_gpu_h"] >= BEST_MIN_GPU_H}
    best = max(measured, key=lambda f: (measured[f]["su_per_gpu_h_90"][0], f), default=None)
    best_lower = measured[best]["su_per_gpu_h_90"][0] if best else None
    for row in rows.values():
        if row["route_gpu_h"] is None or row["su"] is None:
            row["evidence"] = "unknown"
        elif best_lower is not None and "su_per_gpu_h_90" in row and row["su_per_gpu_h_90"][1] < best_lower:
            row["evidence"] = "below_best"
        elif row["su"]:
            row["evidence"] = "measured"
        else:
            row["evidence"] = "not_ruled_out"
    return {"best_min_gpu_h": BEST_MIN_GPU_H, "interval": INTERVAL, "best_family": best,
            "best_su_per_gpu_h_lower": best_lower, "families": rows}
