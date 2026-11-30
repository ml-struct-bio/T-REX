"""T-REX success criteria — single source of truth.

The strict_success rule comes from the Complexa paper (Proteina). Same
rule applies to all backend families because evaluation is performed on
the final generated structure + sequence, regardless of how it was
produced:

  - complexa_*: structure + sequence generated jointly by the diffusion
                model (variant = inference-time search strategy)
  - proteinmpnn_redesign: re-sequences an existing scaffold; the final
                scored structure comes from downstream re-folding
                (structure_refilter)
  - plugin generators (e.g. bindcraft2): structures from the plugin's
                native method

In all cases, the metrics evaluated against thresholds below come from
the FINAL structure scored by a verifier (typically an AF2-class scorer
in the canonical structure_refilter verifier).

Foldseek deduplication is applied AFTER strict_success filtering to
produce the run-level structurally-unique success (SU) count. Strict
successes that fall into the same Foldseek cluster collapse to a single
SU entry.

Packaged defaults are authored in data/config/evaluation/structural_baseline.yaml
and loaded by evaluation_policy.py. STRICT_SUCCESS and NEAR_PASS_MARGINS expose
those packaged defaults. Per-run consumers pass their resolved immutable policy;
changing a campaign's thresholds must not mutate these compatibility constants.
"""

from __future__ import annotations

import math
from typing import Literal
from .evaluation_policy import StructuralBaseline, baseline

# ---------------------------------------------------------------------------
# Strict success rule -- AF2-Multimer protein-complex gate (3 axes below).
# Applied identically to canonical AF2 verifier metrics. Every generator,
# Complexa included, earns strict/SU credit only through its canonical
# structure_refilter evaluation; a method's own scores (for Complexa, the
# complexa_native_* metrics) are diagnostics and evaluation priority only.
# ---------------------------------------------------------------------------
#
# A result is `strict_success` iff ALL three axes pass:
#
#   pLDDT          >= 90.0       (predicted Local Distance Difference Test;
#                                 AlphaFold-style 0-100 confidence, >= 90 = very-high)
#   iPAE           <= 7/31       (=0.2258..; normalized AF2-Multimer interface PAE;
#                                 lower is better)
#   binder_scRMSD  <  1.5  (Å)   (binder backbone Cα RMSD to predicted complex;
#                                 STRICT "<" per official Complexa scRMSD_ca op)
#
# Per-axis thresholds + directions:
#

STRICT_SUCCESS: dict[str, tuple[float, Literal["increase", "decrease"]]] = {
    axis.name: (axis.threshold, axis.direction) for axis in baseline().axes}

# AF2's 64-bin PAE head has breaks 0..31 A and a final center at 31.75 A.
# PAE/31 is a normalized distance, not a probability.
AF2_PAE_NORM_MAX = 31.75 / 31.0
METRIC_RANGE_ATOL = 1e-6


def valid_metric(value: object, *, lower: float = 0.0, upper: float | None = None) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= lower
        and (upper is None or value <= upper + METRIC_RANGE_ATOL)
    )


def canonical_metrics_valid(metrics: dict[str, float], *, pae_max: float = AF2_PAE_NORM_MAX) -> bool:
    """Validate units/ranges before assigning strict, nonstrict or near-miss labels."""
    return (
        valid_metric(metrics.get("pLDDT"), upper=100.0)
        and valid_metric(metrics.get("iPAE"), upper=pae_max)
        and valid_metric(metrics.get("binder_scRMSD"))
    )


def passes_strict_thresholds(*, pLDDT: float, iPAE: float, binder_scRMSD: float,
                             policy: StructuralBaseline | None = None) -> bool:
    """The strict thresholds alone, for callers that already validated units/ranges.

    The single strict predicate: PH admission and the selector kernel call this
    instead of restating the thresholds.
    """
    thresholds = _thresholds(policy)
    return (
        pLDDT >= thresholds["pLDDT"][0]
        and iPAE <= thresholds["iPAE"][0]
        and binder_scRMSD < thresholds["binder_scRMSD"][0]   # official op is strict "<"
    )


def is_strict_success(metrics: dict[str, float], *, policy: StructuralBaseline | None = None) -> bool:
    """Return whether all three required measurements pass the qualification thresholds.

    A missing measurement prevents qualification.
    """
    if not canonical_metrics_valid(metrics):
        return False
    return passes_strict_thresholds(pLDDT=metrics["pLDDT"], iPAE=metrics["iPAE"],
                                    binder_scRMSD=metrics["binder_scRMSD"], policy=policy)


# ---------------------------------------------------------------------------
# Near-miss / near-pass margins
# ---------------------------------------------------------------------------
#
# A result is "near_pass" on a given axis iff it fails strict but the
# deficit is within `NEAR_PASS_MARGINS[axis]`. A result is "near_miss"
# (overall) iff all three strict axes are present, the result is not strict,
# and every axis passes or is within its near-pass margin. A record bound to a
# frozen policy keeps it, including a single-hard-axis allowance when it has one.
#
# Margins are anchored to typical noise scales for each metric:
#
#   pLDDT margin = 5.0   one AlphaFold pLDDT confidence-band width;
#                        pLDDT 85-90 is "almost very-high".
#   iPAE  margin = 0.05  ~22% relative buffer below the 7/31 cut;
#                        iPAE 0.226-0.276 is "almost passing interface".
#   scRMSD margin = 0.3  ~sub-Å Cα backbone noise;
#                        scRMSD 1.5-1.8 Å is "almost passing geometry".
#

NEAR_PASS_MARGINS: dict[str, float] = {
    axis.name: axis.near_pass_margin for axis in baseline().axes}

# One margin means every axis must be pass/near-pass. Larger failures remain
# visible in axis_stats and failure feedback for exploration. A frozen policy with a
# multiplier above 1 keeps its single-hard-axis near-miss classification.
NEAR_MISS_MAX_HARD_FAIL_MARGIN_MULTIPLIER = baseline().near_miss_max_hard_fail_margin_multiplier


def _thresholds(policy):
    """Explicit policy only; never mutate the module-level default constants."""
    return (STRICT_SUCCESS if policy is None else
            {axis.name: (axis.threshold, axis.direction) for axis in policy.axes})


def _margins(policy):
    return (NEAR_PASS_MARGINS if policy is None else
            {axis.name: axis.near_pass_margin for axis in policy.axes})


def is_near_miss(metrics: dict[str, float], *, policy: StructuralBaseline | None = None) -> bool:
    """Identify a complete, nonqualifying result close to the qualification thresholds.

    The default (multiplier 1) requires every axis to pass or lie within its
    near-pass margin. An explicit policy with a larger multiplier keeps its
    single-axis allowance.
    Exact equality at a strict cutoff may have zero deficit and still be nonstrict.
    """
    if is_strict_success(metrics, policy=policy):
        return False
    if not canonical_metrics_valid(metrics):
        return False
    margins = _margins(policy)
    multiplier = (NEAR_MISS_MAX_HARD_FAIL_MARGIN_MULTIPLIER if policy is None
                  else policy.near_miss_max_hard_fail_margin_multiplier)
    if multiplier == 1.0:
        # Inclusive value bounds avoid endpoint subtraction errors such as
        # RMSD 1.8 - 1.5 being slightly larger than the stored margin 0.3.
        return all(metrics[axis] >= thr - margins[axis] if direction == "increase"
                   else metrics[axis] <= thr + margins[axis]
                   for axis, (thr, direction) in _thresholds(policy).items())
    # A policy with a single-hard-axis allowance keeps its exact predicate, including
    # its margin comparisons, rather than reclassifying its rows under the default.
    hard_fail_deficits: list[float] = []
    for axis, (thr, direction) in _thresholds(policy).items():
        v = metrics.get(axis)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False
        if direction == "increase":
            d = max(0.0, thr - v)
        else:
            d = max(0.0, v - thr)
        if d > margins[axis]:
            hard_fail_deficits.append(d / margins[axis])
    if not hard_fail_deficits:
        return True
    return len(hard_fail_deficits) == 1 and hard_fail_deficits[0] <= multiplier



def is_joint_fail(metrics: dict[str, float], *, policy: StructuralBaseline | None = None) -> bool:
    """A result is joint_fail iff pLDDT and iPAE BOTH fail (regardless
    of scRMSD). This is a strong pivot/caution signal, not proof that every
    parent-consuming rescue is impossible.
    """
    p = metrics.get("pLDDT")
    i = metrics.get("iPAE")
    if not valid_metric(p, upper=100.0) or not valid_metric(i, upper=AF2_PAE_NORM_MAX):
        return False
    thresholds, margins = _thresholds(policy), _margins(policy)
    p_fail = p < thresholds["pLDDT"][0] - margins["pLDDT"]
    i_fail = i > thresholds["iPAE"][0] + margins["iPAE"]
    return p_fail and i_fail
