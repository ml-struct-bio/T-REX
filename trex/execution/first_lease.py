"""First lease of a family that has no strict success yet in this run (controller clamp).

A Supervisor ``continue`` (or a standby start) of a GPU family without any strict success in the run
is admitted with at most ``first_lease_cap`` native GPU-h and a review at most ``FIRST_REVIEW_S`` after
approval; more needs an ``extend`` at that review, which sees the launch's progress and the family
comparison. The cap is ``FIRST_LEASE_GPU_H`` or, when the family already has sealed launches with
finals in this run, the smallest GPU-h one of them was charged, whichever is larger, so a family is
never cut below what it was seen to need for its finals. A family with a strict success, a controller
copy and CPU-native work are not clamped.

Example: BindCraft2 has no strict yet and a Supervisor grants 1.5 GPU-h with a 3600 s review. The launch
is admitted with 0.5 GPU-h and a 900 s review; if an earlier BindCraft2 launch produced finals after
0.7 GPU-h, the cap is 0.7.
"""
from __future__ import annotations

#: Native GPU-h of a first lease when the family has no measured launch with finals.
FIRST_LEASE_GPU_H = 0.5
#: Longest first review interval for such a lease.
FIRST_REVIEW_S = 900.0


def strict_families(adapter, state) -> set[str]:
    """Families whose launches in this run produced at least one canonical strict success."""
    from ..schemas import ResultRecord
    families = set()
    for record in adapter.archive.iter_records(ResultRecord, copy_records=False):
        bins = record.bins or {}
        if bins.get("canonical_evaluation_class") != "strict":
            continue
        batch = state["batches"].get(bins.get("generation_launch_id"))
        if isinstance(batch, dict) and batch.get("method_family"):
            families.add(batch["method_family"])
    return families


def first_lease_cap(state, family: str) -> float:
    measured = [b.get("charged_gpu_h") for b in state["batches"].values()
                if b.get("method_family") == family and b.get("batch_sealed") and b.get("final_rows")]
    measured = [m for m in measured if isinstance(m, (int, float)) and not isinstance(m, bool) and m > 0]
    return max(FIRST_LEASE_GPU_H, min(measured)) if measured else FIRST_LEASE_GPU_H


def clamp(batch: dict, state, proven: set[str]) -> dict | None:
    """Clamp a just-approved batch in place; return the record of a change, else None."""
    family = batch.get("method_family")
    if (not family or family in proven or batch.get("native_resource") == "cpu"
            or isinstance(batch.get("su_repeat_origin"), dict)):
        return None
    cap = first_lease_cap(state, family)
    before = (batch["cap_gpu_h"], batch["next_review_after_s"])
    batch["cap_gpu_h"] = min(batch["cap_gpu_h"], cap)
    batch["next_review_after_s"] = min(batch["next_review_after_s"], FIRST_REVIEW_S)
    if (batch["cap_gpu_h"], batch["next_review_after_s"]) == before:
        return None
    record = {"rule": "first_lease_family_without_strict", "family": family,
              "requested_gpu_h": before[0], "cap_gpu_h": batch["cap_gpu_h"], "first_lease_cap_gpu_h": cap,
              "requested_review_s": before[1], "next_review_after_s": batch["next_review_after_s"]}
    batch["first_lease_clamp"] = record
    return record
