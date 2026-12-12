"""Advisory observation records inside the existing tranche ledger transaction.

Records live in ``state["advisory_observations"]`` of ``sequence_tranches.json``
so the GPU reservation shares the campaign ceiling, lock and fsync boundary.
They are NOT canonical L obligations: no molecule claim, no tranche quota, no
strict/SU, and no barrier extension unless the approval recorded an
explicit ``explicit_blocking`` contract. Only transient
failure classes retry once; everything else is terminal ``incomplete``.
"""
from __future__ import annotations

import time
import copy

from ..identity import RecordRef, digest, require_digest

KEY = "advisory_observations"
ACTIVE = frozenset({"queued", "running", "held"})
BARRIER_CONTRACTS = frozenset({"advisory_non_blocking", "explicit_blocking"})


def records(state) -> dict:
    return state.get(KEY, {})


def _reserved(record):
    return record["reserved_gpu_h"]


def reserved_gpu_h(state) -> float:
    from ..execution.ledger_store import item_terms
    return sum(item_terms(state, KEY, _reserved, optional=True))


def blocking_ids(state) -> list[str]:
    """Observations whose approval recorded an explicit blocking contract and are unresolved."""
    return sorted(oid for oid, o in records(state).items()
                  if o["barrier_contract"] == "explicit_blocking"
                  and (o["status"] in ACTIVE or (o["status"] == "incomplete" and not o.get("quarantined"))))


def observation_id(state, request_key: str) -> str:
    return digest([state["archive_id"], "advisory_observation", require_digest(request_key)])


COST_LANES = frozenset({"core", "ph"})


def cost_lane_for(state, batch_id) -> str:
    """Observations of a paired pH block's molecules are pH-lane work."""
    batch = (state.get("batches") or {}).get(batch_id) or {}
    return "ph" if batch.get("admission_mode") == "paired_block" else "core"


def add(state, *, request_key, kind, protocol_id, protocol_spec_sha256, molecule_key, batch_id, input_ref, frozen,
        request_identity, execution_family, attempt_cap_gpu_h, max_attempts, barrier_contract, alias, request,
        cost_lane: str | None = None) -> tuple[str, bool]:
    """Create one record (or attach an alias to the existing exact key). Returns (id, created).

    ``cost_lane`` (``core``/``ph``) defaults to the subject batch's lane; the pH
    lane counts reservation and charges against the bounded pH allocation
    (``tranches._ph_usage``). Tau calibration observations pass ``"ph"``."""
    if barrier_contract not in BARRIER_CONTRACTS:
        raise ValueError("Unknown observation barrier contract")
    lane = cost_lane_for(state, batch_id) if cost_lane is None else cost_lane
    if lane not in COST_LANES:
        raise ValueError("Unknown observation cost lane")
    if lane == "ph" and not state.get("ph_limits"):
        raise ValueError("pH-lane observation needs a configured pH reservation")
    RecordRef(**input_ref)
    oid = observation_id(state, request_key)
    store = state.setdefault(KEY, {})
    existing = store.get(oid)
    if existing is not None:
        if (existing["protocol_id"], existing["kind"], existing["molecule_key"]) != (protocol_id, kind, molecule_key):
            raise ValueError("Observation request key collision")
        if alias not in existing["aliases"]:
            existing["aliases"].append(alias)
        existing["requests"].append(request)
        return oid, False
    worker = execution_family is not None
    cap = float(attempt_cap_gpu_h) if worker else 0.
    if worker and not cap > 0:
        raise ValueError("Worker observation needs a positive attempt cap")
    store[oid] = {
        "observation_id": oid, "request_key": request_key, "kind": kind, "protocol_id": protocol_id,
        "protocol_spec_sha256": protocol_spec_sha256, "molecule_key": molecule_key, "batch_id": batch_id,
        "input_ref": input_ref, "frozen_input": frozen, "request_identity_sha256": digest(request_identity),
        "request_identity": request_identity, "execution_family": execution_family,
        "attempt_cap_gpu_h": cap, "max_attempts": int(max_attempts) if worker else 0,
        "reserved_gpu_h": cap * int(max_attempts) if worker else 0., "barrier_contract": barrier_contract,
        "status": "queued" if worker else "pending_cpu_receipt", "attempts": [], "receipt": None,
        "evaluation_keys": [], "failure_reason": None, "failure_class": None, "quarantined": False,
        "aliases": [alias], "requests": [request], "queued_at": time.time(), "cost_lane": lane,
        "role": "advisory_observation", "canonical_primary": False, "strict_or_SU": False,
        "experimental_endpoints": "unmeasured"}
    return oid, True


def complete_cpu(state, oid, *, receipt: dict):
    obs = records(state)[oid]
    if obs["execution_family"] is not None or obs["status"] not in {"pending_cpu_receipt", "complete"}:
        raise ValueError("Only a CPU receipt observation completes without a worker")
    obs.update(status="complete", receipt=receipt, evaluation_keys=list(receipt.get("evaluation_keys", [])))


def claim(ledger, oid: str, *, token: str) -> int:
    def apply(state):
        from ..execution.allocation_accounting import validate_ledger_authority
        validate_ledger_authority(ledger, state)
        obs = records(state)[oid]
        from ..execution.tranches import consumed_attempts
        if obs["status"] != "queued" or consumed_attempts(obs) >= obs["max_attempts"] or not token:
            raise ValueError("Observation not claimable")
        # An approved observation drains like admitted L despite a lease overrun.
        if obs["execution_family"] == "observation_af2" and state["evaluator_health"] not in {"healthy", "degraded"}:
            raise ValueError("AF2 evaluator unavailable")
        from ..execution.ledger_store import keys_with
        from ..execution.tranches import _attempt_tokens
        if (keys_with(state, KEY, _attempt_tokens, token, optional=True)
                or keys_with(state, "obligations", _attempt_tokens, token)):
            raise ValueError("Attempt token already used")
        obs["attempts"].append({"token": token, "status": "claimed", "charged_gpu_h": 0., "process": None})
        obs["status"] = "running"
        return len(obs["attempts"])
    return ledger._mutate("observation_claim", {"observation_id": oid, "token": token}, apply)


def acknowledge(ledger, oid: str, *, token: str, process: dict):
    if {"pid", "start_ticks", "node", "boot_id"} - process.keys():
        raise ValueError("Incomplete worker process identity")
    def apply(state):
        attempt = records(state)[oid]["attempts"][-1]
        if attempt["token"] != token or attempt["status"] not in {"claimed", "running"}:
            raise ValueError("Process acknowledgement mismatch")
        if attempt["process"] is not None and attempt["process"] != process:
            raise ValueError("Attempt process identity changed")
        attempt.update(status="running", process=copy.deepcopy(process))
    ledger._mutate("observation_ack", {"observation_id": oid, "token": token, "process": process}, apply)


def hold(ledger, oid: str, *, reason: str):
    def apply(state):
        obs = records(state)[oid]
        if obs["status"] != "running":
            raise ValueError("Only active observation attempts may enter a recovery hold")
        obs["status"] = "held"
        obs["attempts"][-1].update(status="held", recovery_reason=reason)
    ledger._mutate("observation_hold", {"observation_id": oid, "reason": reason}, apply)


def finish(ledger, oid: str, *, token: str, cumulative_gpu_h: float, receipt: dict | None = None,
           failure_reason: str | None = None, failure_class: str | None = None,
           partial_receipt: dict | None = None):
    from ..execution.tranches import (ADMINISTRATIVE_FAILURES, ADMINISTRATIVE_NO_BUDGET, TERMINAL_FAILURES,
                                      TRANSIENT_FAILURES, _amount, _readmit_administrative_retry,
                                      consumed_attempts)
    value = _amount(cumulative_gpu_h)
    if (receipt is None) == (failure_reason is None):
        raise ValueError("Provide either a verified receipt or an explicit failure reason")
    if receipt is not None:
        require_digest(receipt["sha256"])
        RecordRef(**receipt["result_ref"])
        if failure_class is not None:
            raise ValueError("A complete receipt has no failure class")
    else:
        failure_class = failure_class or "unclassified"
        if failure_class not in TRANSIENT_FAILURES | TERMINAL_FAILURES | ADMINISTRATIVE_FAILURES:
            raise ValueError("Unknown evaluation failure class")
    payload = {"observation_id": oid, "token": token, "cumulative_gpu_h": value, "receipt": receipt,
               "failure_reason": failure_reason, "failure_class": failure_class}
    if partial_receipt is not None:
        if receipt is not None or failure_reason is None:
            raise ValueError("Partial evidence needs an explicit failed attempt")
        require_digest(partial_receipt["sha256"])
        RecordRef(**partial_receipt["result_ref"])
        payload["partial_receipt"] = partial_receipt
    def apply(state):
        obs = records(state)[oid]
        if partial_receipt is not None and obs["protocol_id"] != "protenix_target_comparison":
            raise ValueError("Partial target-panel evidence belongs to its configured protocol")
        attempt = obs["attempts"][-1]
        if attempt["token"] != token:
            raise ValueError("Attempt token mismatch")
        if attempt.get("finish_sha256") is not None:
            if attempt["finish_sha256"] != digest(payload):
                raise ValueError("Observation completion replay changed")
            return
        if attempt["status"] not in {"claimed", "running", "held"}:
            raise ValueError("Attempt already terminal")
        if value > obs["attempt_cap_gpu_h"] + 1e-10:
            from ..execution.tranches import _record_overrun
            _record_overrun(state, f"observation:{oid}:{len(obs['attempts'])}", kind="observation", subject=oid,
                            lane=obs.get("cost_lane", "core"), cap=obs["attempt_cap_gpu_h"], charged=value,
                            reason=f"Observation lease overrun: {oid}")
        state["spent_gpu_h"] += value
        obs["reserved_gpu_h"] = max(0., obs["reserved_gpu_h"] - obs["attempt_cap_gpu_h"])
        attempt.update(charged_gpu_h=value, finish_sha256=digest(payload),
                       status="succeeded" if receipt else "failed", failure_class=failure_class)
        if receipt is not None:
            obs.update(status="complete", receipt=copy.deepcopy(receipt), evaluation_keys=list(receipt.get("evaluation_keys", [])),
                       reserved_gpu_h=0., failure_reason=None, failure_class=None)
        elif failure_class in ADMINISTRATIVE_FAILURES:
            # Charged, attempt not consumed. The retry reservation is priced on the
            # settled state; without budget the observation closes (charge kept).
            attempt["consumes_attempt"] = False
            if _readmit_administrative_retry(state, lambda s: records(s)[oid], retry_gpu_h=obs["attempt_cap_gpu_h"],
                                             transaction="observation_finish"):
                records(state)[oid].update(status="queued", failure_reason=failure_reason,
                                           failure_class=failure_class, queued_at=time.time())
            else:
                obs.update(status="incomplete", failure_reason=failure_reason, failure_class=failure_class,
                           reserved_gpu_h=0., terminal_basis=ADMINISTRATIVE_NO_BUDGET)
        elif failure_class in TRANSIENT_FAILURES and consumed_attempts(obs) < obs["max_attempts"]:
            obs.update(status="queued", failure_reason=failure_reason, failure_class=failure_class, queued_at=time.time())
        else:
            obs.update(status="incomplete", failure_reason=failure_reason, failure_class=failure_class, reserved_gpu_h=0.,
                       terminal_basis=("transient_retry_exhausted" if failure_class in TRANSIENT_FAILURES
                                       else "nontransient_no_retry"))
        if partial_receipt is not None:
            # Administrative retry can replace the state with a priced copy.
            current = records(state)[oid]
            current["attempts"][-1]["partial_receipt"] = partial_receipt
            current["partial_receipt"] = partial_receipt
    ledger._mutate("observation_finish", payload, apply)


def summary(state) -> dict:
    rows = records(state)
    counts = {}
    for obs in rows.values():
        counts[obs["status"]] = counts.get(obs["status"], 0) + 1
    return {"total": len(rows), "status_counts": counts, "reserved_gpu_h": reserved_gpu_h(state),
            "blocking_ids": blocking_ids(state),
            "meaning": "Advisory observations; never strict/SU, never canonical primary L, experimental endpoints unmeasured."}


def auto_quarantine(ledger) -> list[str]:
    """Quarantine settled terminal incomplete *blocking* observations (as for canonical L).

    Advisory non-blocking records never hold the barrier, so they are left as
    reported incompletes. Incomplete stays incomplete; only the barrier is released.
    """
    state = ledger._read_view()
    if state["evaluator_health"] != "healthy":
        return []
    due = sorted(oid for oid, o in records(state).items()
                 if o["barrier_contract"] == "explicit_blocking" and o["status"] == "incomplete"
                 and not o["quarantined"] and o["reserved_gpu_h"] <= 1e-12
                 and all(a.get("finish_sha256") for a in o["attempts"]))
    if not due:
        return []
    def apply(state):
        for oid in due:
            obs = records(state)[oid]
            if obs["status"] == "incomplete" and not obs["quarantined"]:
                obs.update(quarantined=True, quarantine={"mode": "automatic", "checks": {
                    "evaluator_health": "healthy", "remaining_reservation": "settled_zero"}})
    ledger._mutate("observation_auto_quarantine", {"observation_ids": due}, apply)
    return due
