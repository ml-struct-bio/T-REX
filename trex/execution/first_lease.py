"""First lease of a family that has no strict success yet in this run (controller clamp).

Under the shared decision rules (structural_campaign), a Supervisor ``continue`` (or a standby start)
of a GPU family without any strict success in the run is admitted with at most ``first_lease_cap``
native GPU-h and a review at most ``FIRST_REVIEW_S`` after approval; more needs an ``extend`` at that
review, which sees the launch's progress and the family comparison. The cap is ``FIRST_LEASE_GPU_H``
or, when the family already has sealed launches with finals in this run, the smallest GPU-h one of
them was charged, whichever is larger. A family with a strict success, a controller copy and
CPU-native work are not clamped.

A first lease is not ended before its launch has produced a final: a running clamped launch with no
final ``EXTEND_LEAD_S`` before its clamped cap is extended once, by the controller, to the GPU-h the
Supervisor approved (``extend_without_finals``), if the campaign budget covers it. A launch that
produced a final by then keeps the clamped cap.

Example: BindCraft2 has no strict yet and a Supervisor grants 1.5 GPU-h with a 3600 s review. The launch
is admitted with 0.5 GPU-h and a 900 s review; if an earlier BindCraft2 launch produced finals after
0.7 GPU-h, the cap is 0.7. If the launch still has no final 10 minutes before its 0.5 GPU-h, its cap
returns to 1.5 GPU-h.
"""
from __future__ import annotations

import time

#: Native GPU-h of a first lease when the family has no measured launch with finals.
FIRST_LEASE_GPU_H = 0.5
#: Longest first review interval for such a lease.
FIRST_REVIEW_S = 900.0
#: Seconds before a clamped cap at which a first lease without finals is extended to its approved GPU-h.
EXTEND_LEAD_S = 600.0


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


def _near_cap(lease: dict, launched_at: float, now: float) -> bool:
    """A running GPU lease of at least ``FIRST_LEASE_GPU_H`` that its cap (not its expiry) ends within
    ``EXTEND_LEAD_S``. Read from the cached lease view, so most launches never reach the ledger."""
    cap = lease.get("cap_gpu_h")
    if (lease.get("native_resource") == "cpu" or lease.get("stop_requested") or lease.get("batch_sealed")
            or isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap < FIRST_LEASE_GPU_H):
        return False
    cap_end = launched_at + cap * 3600.0
    expires = lease.get("lease_expires_at")
    return (not isinstance(expires, (int, float)) or cap_end <= expires) and cap_end - now <= EXTEND_LEAD_S


def _extend(batch: dict, state: dict, now: float) -> dict | None:
    """Return the cap of a clamped first lease without finals to its approved GPU-h; else None."""
    from .deadline import single_worker_gpu_cap
    record = batch.get("first_lease_clamp")
    if (not isinstance(record, dict) or "first_lease_extension" in batch or batch.get("batch_sealed")
            or batch.get("stop_requested") or batch.get("final_rows") or batch.get("invalid_finals")):
        return None
    cap = max(batch["charged_gpu_h"], single_worker_gpu_cap(
        record["requested_gpu_h"], deadline=state.get("allocation_deadline_epoch"),
        start=batch.get("dispatched_at", now)))
    if cap <= batch["cap_gpu_h"]:
        return None
    extension = {"rule": "first_lease_without_finals", "at": now, "cap_gpu_h_before": batch["cap_gpu_h"],
                 "cap_gpu_h": cap}
    batch["cap_gpu_h"] = cap
    batch["lease_revision"] = batch.get("lease_revision", 1) + 1
    batch["first_lease_extension"] = extension
    return extension


def extend_without_finals(ledger, running, checked: set, *, now: float | None = None) -> list[dict]:
    """Extend, once, each running clamped first lease that has no final ``EXTEND_LEAD_S`` before its cap.

    ``running`` are busy worker slots; ``checked`` (kept by the caller) holds the launches already
    decided, so each launch reaches the ledger at most once. The ledger's budget check applies: an
    extension the campaign ceiling cannot cover is refused and recorded, and the launch ends at its
    clamped cap. Returns the records of the extensions and refusals."""
    from .tranches import ReservationRejected
    now = time.time() if now is None else now
    records = []
    for slot in running:
        cand = getattr(slot, "cand", None)
        cid = getattr(cand, "candidate_id", None)
        delta = getattr(cand, "config_delta", None) or {}
        launched_at = getattr(slot, "launched_at", None)
        if (cid is None or cid in checked or getattr(slot, "gpu_id", None) == "cpu"
                or delta.get("tranche_obligation_id") or delta.get("evaluator_canary_id") or delta.get("observation_id")
                or isinstance(launched_at, bool) or not isinstance(launched_at, (int, float))):
            continue
        try:
            lease = ledger.lease(cid)
        except (KeyError, ValueError, OSError):
            continue
        if not _near_cap(lease, launched_at, now):
            continue
        checked.add(cid)

        def extend(state, cid=cid):
            batch = state["batches"].get(cid)
            return _extend(batch, state, now) if isinstance(batch, dict) else None

        try:
            record = ledger._mutate("first_lease_extension", {"candidate_id": cid}, extend)
        except ReservationRejected as exc:
            refusal = {"rule": "first_lease_without_finals", "at": now, "refused": str(exc)[:400]}

            def refuse(state, cid=cid, refusal=refusal):
                state["batches"][cid]["first_lease_extension"] = refusal
                return refusal

            record = ledger._mutate("first_lease_extension", {"candidate_id": cid, "refused": True}, refuse)
        except OSError:
            checked.discard(cid)  # a storage error decides nothing: the next pass tries this launch again
            raise
        if record is not None:
            records.append({"candidate_id": cid, **record})
    return records
