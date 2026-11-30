"""Scoped, rebuildable execution history. Ledger facts, never scientific conclusions.

One batch is one approved launch, not one independent experimental replicate.
Closed batches participate. Row revisions of the same namespaced parent are
grouped for history only; their original hashes are retained, never rebound.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import time

from .identity import RecordRef, digest

PROFILE = "parent_execution_history_v1"


def parent_key(ref):
    if not isinstance(ref, dict) or ref.get("kind") != "result":
        return None
    if not ref.get("archive_id") or not ref.get("local_id"):
        return None
    return digest({k: ref[k] for k in ("archive_id", "kind", "local_id")})


def _attempt(batch_id, batch, obligations, candidate):
    contract = candidate.get("intent_contract") or {}
    parent = contract.get("execution_parent_ref")
    dispatch = batch.get("dispatch_state")
    # A closed reservation alone does not prove that a process was dispatched.
    dispatched = True if batch.get("dispatched_at") is not None else (
        False if dispatch in {"reserved", "claimed"} else None)
    ids = sorted(set(batch.get("observation_ids") or []))
    observations = [{"obligation_id": oid, "status": obligations[oid].get("status", "unknown"),
                     "receipt_ref": obligations[oid].get("receipt_ref"),
                     "failure_reason": obligations[oid].get("failure_reason"),
                     "withheld": bool(obligations[oid].get("L_values_withheld"))}
                    for oid in ids if oid in obligations]
    config = candidate.get("config_delta")
    return {"batch_id": batch_id, "parent_ref": parent,
            "parent_result_id": candidate.get("parent_result_id"),
            "method_family": batch.get("method_family") or candidate.get("method_family"),
            "frozen_parent_sha256": (contract.get("frozen_parent") or {}).get("sha256"),
            "frozen_metric_reference_sha256": (contract.get("frozen_metric_reference") or {}).get("sha256"),
            "config_delta": config, "config_delta_sha256": digest(config) if config is not None else None,
            "approved_at": batch.get("approved_at"), "dispatched_at": batch.get("dispatched_at"),
            "dispatched": dispatched, "dispatch_state": dispatch, "batch_sealed": batch.get("batch_sealed"),
            "expected_observations": len(ids), "observations": observations,
            "missing_obligation_ids": sorted(set(ids) - set(obligations))}


class ParentHistoryIndex:
    """Disposable in-process cache; rebuilt on resume, updated per changed batch.

    Every projection checks fingerprints of all current batches and obligations,
    including closed batches. Revision reuse cannot return stale history. The
    authoritative ledger is still scanned, not a model-readable archive dump.
    """

    def __init__(self):
        self._batches = {}

    def project(self, origin, state, candidates=None):
        begun, hits = time.perf_counter(), 0
        candidates = candidates or {}
        obligations = state.get("obligations") or {}
        fresh, attempts = {}, []
        for bid, batch in sorted((state.get("batches") or {}).items()):
            candidate = batch.get("approved_candidate") or candidates.get(bid) or {}
            selected = {oid: obligations.get(oid) for oid in set(batch.get("observation_ids") or [])}
            fingerprint = digest([origin, batch, selected, candidate])
            previous = self._batches.get(bid)
            hits += int(bool(previous and previous[0] == fingerprint))
            # Own a changed batch once. Ledger dictionaries may change later;
            # readers share these settled facts without decorating them.
            item = previous[1] if previous and previous[0] == fingerprint else deepcopy(_attempt(
                bid, batch, obligations, candidate))
            fresh[bid] = (fingerprint, item)
            attempts.append(item)
        self._batches = fresh

        by_parent, unresolved, foreign = {}, [], []
        for item in attempts:
            ref = item["parent_ref"]
            key = parent_key(ref)
            if key is None:
                # The current local parent ID establishes identity, not a measurement revision.
                if item["parent_result_id"]:
                    ref = {"archive_id": origin, "kind": "result", "local_id": item["parent_result_id"]}
                    key = parent_key(ref)
                else:
                    unresolved.append(item["batch_id"])
                    continue
            if ref["archive_id"] != origin:
                foreign.append(item["batch_id"])
                continue
            group = by_parent.setdefault(key, {"parent_identity": {k: ref[k] for k in
                                            ("archive_id", "kind", "local_id")}, "attempts": []})
            group["attempts"].append(item)

        times = [v for a in attempts for v in (a["approved_at"], a["dispatched_at"])
                 if isinstance(v, (int, float))]
        coverage = {"profile": PROFILE, "archive_id": origin, "ledger_revision": state.get("revision"),
                    "source_sha256": digest(state), "source": "all_batches_in_current_ledger",
                    "batch_count": len(attempts), "unattributed_batches": len(unresolved),
                    "foreign_parent_batches": len(foreign), "imported_archives": [],
                    "recorded_time_range": [min(times), max(times)] if times else None,
                    "missing_obligations": sum(len(a["missing_obligation_ids"]) for a in attempts),
                    "scope": "Ledger coverage only; executions missing from the ledger are not asserted absent.",
                    "absence_meaning": "No attributed batch within this coverage is not a claim that a parent has never been tried.",
                    "status": "partial" if unresolved or foreign or any(a["missing_obligation_ids"] for a in attempts)
                              else "complete_within_ledger"}
        entries, summaries = [], {}
        for key, group in sorted(by_parent.items()):
            items = group["attempts"]
            # One observation identity may be reused by multiple batches. Count once.
            obs = {o["obligation_id"]: o for a in items for o in a["observations"]}
            summary = {"scope": "All recorded revisions and method/config variants of this parent; not one exact setup.",
                       "approved_batches": len(items),
                       "dispatched_batches": sum(a["dispatched"] is True for a in items),
                       "not_dispatched_batches": sum(a["dispatched"] is False for a in items),
                       "dispatch_unknown_batches": sum(a["dispatched"] is None for a in items),
                       "expected_observations": len({oid for a in items for oid in
                           [*[o["obligation_id"] for o in a["observations"]], *a["missing_obligation_ids"]]}),
                       "observation_status_counts": dict(sorted(Counter(o["status"] for o in obs.values()).items())),
                       "method_family_batches": dict(sorted(Counter(a["method_family"] or "unrecorded" for a in items).items())),
                       "method_config_delta_variants": len({(a["method_family"], a["config_delta_sha256"]) for a in items})}
            row = {"schema": "trex.parent-execution-history.v1", **group, "summary": summary,
                   "coverage": coverage,
                   "meaning": "Prior execution, not independent support or a prohibition on repeating a method."}
            ref = RecordRef(origin, "receipt", "parent_history:" + key, digest(row))
            entries.append((ref, row))
            summaries[key] = {**summary, "detail_ref": ref.to_dict()}
        # Entries are source facts, read-only to consumers. Display coverage is
        # a separate flat mapping; decorating it cannot change a hashed row.
        # summary_for copies only the small parent view that a caller uses.
        result = (entries, summaries, dict(coverage))
        self.last_audit = {"elapsed_s": time.perf_counter() - begun, "batches": len(attempts),
                           "cache_hits": hits, "rebuilt_batches": len(attempts) - hits,
                           "parents": len(summaries), "ledger_revision": state.get("revision")}
        return result


def summary_for(ref, summaries):
    return deepcopy(summaries.get(parent_key(ref), {
        "status": "no_attributed_batch_in_covered_ledger"}))
