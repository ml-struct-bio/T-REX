"""Durable sequence-tranche admission and resource reservations.

This is a transaction ledger used by the existing controller, not a planner.
All changes (claim, admission, reservation, attempt, cost) share one flock and
fsync/replace boundary.

The ledger uses one current storage representation:

* the state is a canonical compact JSON snapshot (the encoding ``identity.digest``
  hashes) plus an append-only journal of the members and items each later commit
  changed (``ledger_store``); folding the journal onto the snapshot gives the committed
  state. A mutation that leaves the state unchanged commits no new revision;
* the event history is an append-only JSON-lines file next to the state
  (``sequence_tranches.events.jsonl``), never rewritten;
* large immutable sub-objects (the frozen target profile embedded in a final
  row's request identity) are content-addressed blobs (``ledger_blobs/``)
  referenced by SHA256; request keys and row fingerprints are still computed
  over the expanded identity, independently of the compact storage encoding;
* an admitted obligation references its final row (dispatch fields only)
  instead of copying the row's frozen input (``obligation_frozen_input``);
* lease watchers read each generation lease from the ledger files themselves, without
  the lock (writers replace the snapshot atomically and only append to the journal, so one
  read sees one committed revision); a commit hands its lease views to the readers of its
  process, so the files are parsed only after another process's commit (one source, no
  per-lease copies).
"""
from __future__ import annotations

import copy
import fcntl
import functools
import hashlib
import json
import math
import operator
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from ..identity import RecordRef, archive_uuid, atomic_json, digest, exclusive_lock, require_digest, storage_write
from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
from .ledger_store import (ALL, JOURNAL_FILE, REUSE_CHECK_ENV, _durable_write, _encode, _file_identity,
                           item_terms, keys_with, read_folded, read_only, savepoint, shared_members,
                           sorted_values, store_for)

PROFILE = "sequence_evaluation_batches"
# The evaluation obligation is per launch; it is not a
# campaign-wide planning stop (campaign config controller.barrier_scope).
BARRIER_SCOPE = "launch_evaluation_obligation"
TRANCHE_SIZE = 16  # Default when the config omits it; campaigns author the value in YAML.


def _reads_only(fn):
    """A pure read helper: what it reads of a tracked ledger state is not marked as touched."""
    @functools.wraps(fn)
    def wrapper(state, *args, **kwargs):
        with read_only(state):
            return fn(state, *args, **kwargs)
    return wrapper


def evaluation_tranche_size(config=None):
    """One frozen initial quota and default tail increment; explicit tails stay explicit."""
    return _count((config or {}).get("evaluation_tranche_size", TRANCHE_SIZE))
#: Every final of the launch was claimed by another launch -- no own obligation, no own evidence.
ALL_CLAIMED = "all_claimed_by_other_launches"
MAX_ATTEMPTS = 2
# Committed L that has not reached a terminal state yet. Scheduling state: it
# gates a launch's evidence and that batch's tail, never campaign planning.
ACTIVE_OBLIGATION_STATUSES = frozenset({"queued", "running", "held"})
PH_MAX_GPU_FRACTION = 0.1  # campaign config ph_pilot.initial_reserved_worker_GPU_fraction_max
# Only these retry once. Anything unclassified is terminal (never a blind retry).
TRANSIENT_FAILURES = frozenset({"oom", "timeout", "process_exit", "io", "evaluator_infrastructure"})
TERMINAL_FAILURES = frozenset({"identity", "evaluator_identity", "receipt", "mapping", "input_invalid", "unclassified"})
# A campaign shutdown, scheduler stop or drain/allocation deadline ends an
# attempt for administrative reasons. It is charged but does not consume an attempt, and
# it says nothing about the evaluator's health.
ADMINISTRATIVE_FAILURES = frozenset({"administrative_interrupt"})
# Terminal basis of an administratively interrupted attempt whose retry
# reservation does not fit the ceiling. Charged, attempt not consumed, reservation 0;
# an operational closure (auto-quarantine releases the barrier), never an evaluation result.
ADMINISTRATIVE_NO_BUDGET = "administrative_no_budget"
# Event name and tail request-id prefix of an idle-worker backfill admission.
IDLE_BACKFILL = "idle_backfill"
# Full-launch evaluation: request-id prefix of a closed launch's automatic tail.
FULL_LAUNCH = "full_launch"


def _attempt_tokens(record) -> tuple:
    return tuple(a["token"] for a in record["attempts"])


def _token_used(state, token) -> bool:
    return bool(keys_with(state, "obligations", _attempt_tokens, token))


def _request_key(obligation) -> tuple:
    return (obligation["request_key"],)


# Per-item terms of the budget sums (``ledger_store.item_terms``): the same terms the scans summed, in the
# same member order, summed by the same built-in (``sum`` for a ``sum``, ``+`` in order for a loop), so the
# results are the same bits. None marks an item a filtered scan skipped.
_present = functools.partial(operator.is_not, None)
_first, _second, _third = operator.itemgetter(0), operator.itemgetter(1), operator.itemgetter(2)


def _fold(values, start):
    """``start + v1 + v2 + ...`` in order (a ``+=`` loop)."""
    return functools.reduce(operator.add, values, start)


def consumed_attempts(obligation) -> int:
    """Attempts that count toward the attempt limit (administrative interrupts do not)."""
    return sum(1 for attempt in obligation["attempts"] if attempt.get("consumes_attempt", True))
# Evaluator-wide (not candidate-specific) causes counted toward runtime outage.
INFRASTRUCTURE_FAILURES = frozenset({"evaluator_infrastructure", "io", "evaluator_identity"})
# A deterministic runner traceback is terminal for its input, but the
# same normalized signature on distinct molecules in a row is evaluator-wide.
SIGNATURE_FAILURES = frozenset({"input_invalid"})
PH_RELEASE_REASONS = frozenset({"lane_unavailable", "no_eligible_parent", "generation_stopped", "operator",
                                "lane_exhausted",  # no further paired block can be admitted
                                "yield_to_core"})  # the unused reservation is what refuses core work
EPS = 1e-10

LEDGER_SCHEMA = "trex.sequence-tranches.v1"
STORAGE_VERSION = 3
EVENTS_FILE = "sequence_tranches.events.jsonl"
BLOB_DIR = "ledger_blobs"
BLOB_REF_SCHEMA = "trex.ledger-blob-ref.v1"
FROZEN_ROW_REFERENCE = "final_row_reference_v1"
# Dispatch/verification fields an obligation keeps; everything else is read from its final row.
OBLIGATION_FROZEN_KEYS = ("path", "file_sha256", "reference_path", "reference_sha256", "pose_sha256", "chain_map")
LEASE_FIELDS = ("cap_gpu_h", "cap_wall_h", "native_resource", "lease_expires_at", "stop_requested", "batch_sealed", "dispatch_state", "lease_revision")


class ReservationRejected(ValueError):
    """A proposed transaction exceeded a ceiling; durable state is unchanged."""


class TailRejected(ValueError):
    """Typed refusal of a tranche-tail extension (one rule for both entry points)."""

    def __init__(self, code, reason, **details):
        super().__init__(reason)
        self.code, self.details = code, details


def _amount(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Resource amount must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError("Resource amount out of range")
    return float(value)


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 1024:
        raise ValueError("Unique count must be an integer in 1..1024")
    return value


# ---------------------------------------------------------------------------
# Encoding, blobs and events
# ---------------------------------------------------------------------------

def _detached(value):
    """A copy of a mutation result that shares no container with the ledger state.

    Exceptions inside it (for example ``ActionRejected`` receipts in an ``ActionResult``) are kept as
    they are: they are not ledger state, and some cannot be rebuilt by ``copy.deepcopy``."""
    memo, seen, stack = {}, set(), [value]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, BaseException):
            memo[id(item)] = item
            continue
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend(item)
        if hasattr(item, "__dict__") and not isinstance(item, type):
            stack.extend(vars(item).values())
    return copy.deepcopy(value, memo)


def _prepare_loaded(state: dict) -> None:
    """What every loaded (or reused committed) state gets before it is read or mutated."""
    if measured_reservation(state):
        # Earlier open rounds were priced at the latest settled rate. Pin that rate
        # before the next mutation changes the sample. Closed rounds have no open slots.
        for rid in keys_with(state, "rounds", _round_tags, "unpinned"):
            _set_round_reserve(state, state["rounds"][rid])
    _check_budget(state)


def _round_tags(round_) -> tuple:
    if round_["tranche_sealed"]:
        return ()
    return ("open",) if "attempt_reserve_gpu_h" in round_ else ("open", "unpinned")


def _prepare_view(state: dict) -> dict:
    """``_prepare_loaded`` for a shared view: pinned rounds are copies, the shared ones stay as they are."""
    state = dict(state)
    if measured_reservation(state):
        unpinned = keys_with(state, "rounds", _round_tags, "unpinned")
        if unpinned:
            rounds = state["rounds"] = dict(state["rounds"])
            for rid in unpinned:
                rounds[rid] = dict(rounds[rid])
            for rid in unpinned:
                _set_round_reserve(state, rounds[rid])
    _check_budget(state)
    return state


@contextmanager
def _shared_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


_BLOB_TEXT: dict = {}


def is_blob_ref(value) -> bool:
    return isinstance(value, dict) and value.get("schema") == BLOB_REF_SCHEMA


def blob_ref(sha256: str) -> dict:
    return {"schema": BLOB_REF_SCHEMA, "sha256": require_digest(sha256)}


def put_blob(root: Path, value) -> str:
    """Write-once content-addressed blob; returns its SHA256 (= digest(value))."""
    text = _encode(value)
    sha = hashlib.sha256(text.encode()).hexdigest()
    path = Path(root) / BLOB_DIR / f"{sha}.json"
    if (str(root), sha) not in _BLOB_TEXT or not path.exists():
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Ledger blob corrupted")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _durable_write(path, text)
        _BLOB_TEXT[(str(root), sha)] = text
    return sha


def load_blob(root: Path, sha256: str):
    key = (str(root), require_digest(sha256))
    text = _BLOB_TEXT.get(key)
    if text is None:
        text = (Path(root) / BLOB_DIR / f"{sha256}.json").read_text()
        if hashlib.sha256(text.encode()).hexdigest() != sha256:
            raise ValueError("Ledger blob content does not match its SHA256")
        _BLOB_TEXT[key] = text
    return json.loads(text)


def request_target_sha256(request_identity) -> str | None:
    """Digest the supplied target profile or read its current stored blob identity."""
    target = (request_identity or {}).get("target") if isinstance(request_identity, dict) else None
    if target is None:
        return None
    return target["sha256"] if is_blob_ref(target) else digest(target)


SAME_AS_SCHEMA = "trex.ledger-same-as-frozen-field.v1"
# request identity field -> the frozen-input field that holds the identical pose identity
SAME_AS_FIELDS = {"input_pose": "identity", "metric_reference": "reference_identity"}


def expand_request_identity(root: Path, request_identity: dict, frozen: dict | None = None) -> dict:
    """The full request identity (the one whose digest is the row's request key).

    ``frozen`` is the row's frozen input; it is needed when the identity
    references pose identities stored beside it in the current compact row."""
    out = dict(request_identity)
    target = out.get("target")
    if is_blob_ref(target):
        out["target"] = load_blob(root, target["sha256"])
    for key, field in SAME_AS_FIELDS.items():
        value = out.get(key)
        if isinstance(value, dict) and value.get("schema") == SAME_AS_SCHEMA:
            if frozen is None or field not in frozen:
                raise ValueError(f"Request identity field {key} references a frozen field that is absent")
            out[key] = frozen[field]
    return out


def _compact_frozen(root: Path, frozen: dict) -> dict:
    identity = frozen.get("request_identity")
    if not isinstance(identity, dict):
        return frozen
    compact = dict(identity)
    if isinstance(compact.get("target"), dict) and not is_blob_ref(compact["target"]):
        compact["target"] = blob_ref(put_blob(root, compact["target"]))
    for key, field in SAME_AS_FIELDS.items():
        if field in frozen and compact.get(key) == frozen[field]:
            compact[key] = {"schema": SAME_AS_SCHEMA, "field": field}
    return {**frozen, "request_identity": compact}


def _obligation_frozen(frozen: dict) -> dict:
    out = {k: frozen[k] for k in OBLIGATION_FROZEN_KEYS if k in frozen}
    reference = frozen.get("reference_identity")
    if isinstance(reference, dict) and "pose_sha256" in reference:
        out["reference_pose_sha256"] = reference["pose_sha256"]
    out["storage"] = FROZEN_ROW_REFERENCE
    return out


def obligation_frozen_input(state, obligation) -> dict:
    """Resolve an obligation's exact final-row reference in the current ledger."""
    frozen = obligation["frozen_input"]
    if not isinstance(frozen, dict) or frozen.get("storage") != FROZEN_ROW_REFERENCE:
        raise ValueError("Unsupported obligation frozen-input storage: expected a final-row reference")
    batch = (state.get("batches") or {}).get(obligation.get("batch_id"))
    rows = [row for row in (batch or {}).get("final_rows", [])
            if row.get("source_ref") == obligation.get("source_ref")]
    if len(rows) != 1:
        raise ValueError("Obligation final-row reference does not resolve")
    full = rows[0]["frozen_input"]
    if _obligation_frozen(full) != frozen:
        raise ValueError("Obligation dispatch fields differ from its final row")
    return full


def resolved_obligation(state, obligation) -> dict:
    """Obligation with its full frozen input (readers that verify pose identities)."""
    return {**obligation, "frozen_input": obligation_frozen_input(state, obligation)}


def _validate_current_storage(state) -> None:
    """Unsupported saved representations fail before reads or mutations use them."""
    if not isinstance(state, dict) or state.get("storage") not in (
            TrancheLedger._storage_descriptor(), TrancheLedger._storage_descriptor(2)):
        raise ValueError("Unsupported tranche ledger storage representation")
    if "evaluation_tranche_size" not in state or "lease_overrun_policy" not in state:
        raise ValueError("Current tranche storage requires its frozen quota and lease-overrun policy")
    _count(state["evaluation_tranche_size"])
    if state["lease_overrun_policy"] not in {"budget_only", "operator_acknowledgement"}:
        raise ValueError("Unknown saved tranche lease-overrun policy")
    if "events" in state:
        raise ValueError("Unsupported in-state tranche events; use the current append-only event log")
    if state.get("resource_violation") is not None:
        raise ValueError("Unsupported global tranche resource latch; current overruns are per lease")


def _validate_stored_batch(batch) -> None:
    """Saved final rows use blobs."""
    for row in batch["final_rows"]:
        frozen = row.get("frozen_input")
        identity = frozen.get("request_identity") if isinstance(frozen, dict) else None
        if not isinstance(identity, dict):
            continue
        target = identity.get("target")
        if isinstance(target, dict):
            if not is_blob_ref(target) or set(target) != {"schema", "sha256"}:
                raise ValueError("Unsupported embedded tranche target profile; expected its content-addressed blob")
            require_digest(target["sha256"])
        for key, field in SAME_AS_FIELDS.items():
            if field in frozen and identity.get(key) == frozen[field]:
                raise ValueError("Unsupported duplicated tranche pose identity; expected a frozen-field reference")


def _validate_stored_obligation(obligation) -> None:
    """Obligations retain only exact row references."""
    frozen = obligation.get("frozen_input")
    if not isinstance(frozen, dict) or frozen.get("storage") != FROZEN_ROW_REFERENCE:
        raise ValueError("Unsupported obligation frozen-input storage: expected a final-row reference")


def _validate_stored_inputs(state, changed=None) -> None:
    """Saved final rows use blobs; obligations retain only exact row references.

    ``changed`` ({member: keys or ALL}) limits the check to the items a fold or commit changed."""
    for name, check in (("batches", _validate_stored_batch), ("obligations", _validate_stored_obligation)):
        members = state[name]
        keys = ALL if changed is None else changed.get(name, ())
        for key in (list(members) if keys is ALL else keys):
            if key in members:
                check(members[key])


def load_state(root: Path) -> dict:
    """The committed ledger state of ``root`` (snapshot + journal), read without the lock.

    For readers outside a process that holds the ledger (reports, audits, the cutoff receipt);
    ``digest`` of it is the ledger's content hash, the same for every storage version."""
    state = read_folded(Path(root) / "sequence_tranches.json")[0]
    if not isinstance(state, dict) or state.get("schema") != LEDGER_SCHEMA:
        raise ValueError("Unknown tranche ledger schema")
    _validate_current_storage(state)
    _validate_stored_inputs(state)
    return state


def committed_events(root: Path, state: dict) -> list[dict]:
    """Read committed log entries, keeping the last logged event per revision.

    A crash can append an event before the state replacement commits. Entries
    beyond the saved state revision remain uncommitted and are excluded.
    """
    _validate_current_storage(state)
    logged = {}
    path = Path(root) / EVENTS_FILE
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                logged[row["revision"]] = row
    return [logged[revision] for revision in sorted(logged) if revision <= state["revision"]]


def _lease_view(batch_id, batch) -> dict:
    return {"schema": "trex.tranche-lease.v1", "candidate_id": batch_id,
            **{k: batch.get(k) for k in LEASE_FIELDS}, "stop_requested": bool(batch.get("stop_requested")),
            "lease_revision": batch.get("lease_revision", 1)}


@_reads_only
def _lease_views(state) -> dict:
    return {bid: _lease_view(bid, b) for bid, b in state["batches"].items()}


# ---------------------------------------------------------------------------
# Commitments, overruns and the budget invariant
# ---------------------------------------------------------------------------

def _invalid_final_labels(batch) -> dict:
    """{rejection label: count} for one batch's invalid finals.

    The label is the ``reason`` ``reject_invalid_final`` recorded (the target-copy guard's
    ``binder_is_target_copy``, ``exit_status=nonzero_exit``, the ``final_mismatch_label``
    verdicts, ...). Constant-size by construction: the label vocabulary is small and
    fixed, and no row identity is carried.
    """
    labels: dict[str, int] = {}
    for payload in (batch.get("invalid_finals") or {}).values():
        label = str((payload or {}).get("reason") or "unlabelled")
        labels[label] = labels.get(label, 0) + 1
    return dict(sorted(labels.items()))


#: Measured evaluation reservation (opt-in ``execution.evaluation_reservation: measured``):
#: no L reservation until this many core evaluation attempts have finished, then the
#: nearest-rank quantile below of their measured GPU-h, never above the attempt cap.
L_RESERVE_MIN_ATTEMPTS = 8
L_RESERVE_QUANTILE = 0.95


def inline_evaluated(batch) -> bool:
    """A launch whose finals are judged by Complexa's own AF2 check (no canonical L)."""
    return batch.get("evaluation_source") == COMPLEXA_INLINE_SOURCE


def measured_reservation(state) -> bool:
    return state.get("L_reservation") == "measured"


def _finished_core_costs(obligation) -> tuple:
    if obligation.get("cost_lane", "core") != "core":
        return ()
    return tuple(a["charged_gpu_h"] for a in obligation["attempts"] if a.get("finish_sha256") is not None)


def _measured_attempt_costs(state) -> list[float]:
    return sorted_values(state, "obligations", _finished_core_costs)


def L_attempt_reserve(state, lane="core") -> float:
    """GPU-h reserved per future evaluation attempt.

    Default: the attempt cap (worst case). Measured mode, core lane: zero until
    L_RESERVE_MIN_ATTEMPTS attempts have finished, then their nearest-rank
    L_RESERVE_QUANTILE, capped at the attempt cap. The cap itself (overrun record)
    is unchanged; a charge above the reserved amount is excess, never a commitment.
    """
    cap = state["L_cap_gpu_h"]
    if not measured_reservation(state) or lane != "core":
        return cap
    costs = _measured_attempt_costs(state)
    if len(costs) < L_RESERVE_MIN_ATTEMPTS:
        return 0.
    rank = max(1, math.ceil(L_RESERVE_QUANTILE * len(costs)))
    return min(cap, costs[rank - 1])


def _obligation_attempt_reserve(state, obs) -> float:
    """Per-attempt reservation fixed when the obligation was admitted."""
    return obs.get("attempt_reserve_gpu_h", state["L_cap_gpu_h"])


def _set_round_reserve(state, round_):
    batch = state["batches"][round_["batch_id"]]
    lane = "ph" if "cpu_cap_core_h" in batch else "core"
    round_["attempt_reserve_gpu_h"] = L_attempt_reserve(state, lane)


def unfilled_round_reserve(state, round_):
    """GPU-hours held for sequence slots that can still receive their first evaluation."""
    return _unfilled(round_, state["L_cap_gpu_h"])


def _unfilled(round_, cap):
    if round_["tranche_sealed"]:
        return 0.
    slots = max(0, round_["quota"] - len(round_["admitted"]))
    return slots * MAX_ATTEMPTS * round_.get("attempt_reserve_gpu_h", cap)


def _native_reserve(batch):
    return None if batch["batch_sealed"] else max(0., batch["cap_gpu_h"] - batch["charged_gpu_h"])


def _reserved_gpu_h(record):
    return record["reserved_gpu_h"]


def _reserved(state):
    native = sum(filter(_present, item_terms(state, "batches", _native_reserve)))
    unfilled = sum(item_terms(state, "rounds", _unfilled, state["L_cap_gpu_h"])) if state["rounds"] else 0
    evaluations = sum(item_terms(state, "obligations", _reserved_gpu_h))
    # An open (reserved, not yet settled) pH auxiliary job such as Stage A
    # center preparation is a commitment, like an unsealed native lease.
    auxiliary = sum(x["gpu_h"] for x in state.get("ph_auxiliary_costs", {}).values() if x.get("status") == "reserved")
    canaries = sum(c["reserved_gpu_h"] for c in state.get("evaluator_canaries", {}).values())
    return (native + unfilled + evaluations + auxiliary + canaries + _observation_reserved(state)
            + _calibration_pending(state))


def _calibration_pending(state) -> float:
    """Tau-calibration repeats committed by reserved Stage A blocks, not yet admitted.

    The single accounting path of a controller-dispatched calibration repeat:
    committed here from its block's reservation (pH lane), then admitted as an
    advisory observation record with ``cost_lane="ph"`` (reservation moves from this
    pending amount to the record, ``_observation_reserved``/``_ph_observations``),
    charged once by ``observations.ledger.finish`` (``spent_gpu_h``) with any
    overrun recorded per lease. Never also charged through ``charge_ph_auxiliary``.
    """
    from ..proton.tau_calibration import ph_calibration_pending
    return ph_calibration_pending(state)


def _observation_reserved(state):
    """Advisory observations share the campaign ceiling (trex.observations.ledger)."""
    from ..observations.ledger import reserved_gpu_h
    return reserved_gpu_h(state)


def _blocking_observations(state):
    """Only an approval-recorded explicit_blocking contract joins the barrier."""
    from ..observations.ledger import blocking_ids
    return blocking_ids(state)


def _ph_observations(state):
    from ..observations.ledger import records
    return [o for o in records(state).values() if o.get("cost_lane") == "ph"]


def _overrun_excess(state) -> dict:
    """Measured cost beyond each lease's own cap (recorded overruns), by lane.

    Charges are always recorded; the part beyond a lease cap was never
    committed, so the commitment invariant excludes it while new commitments
    are checked against the real spend (``_check_budget``)."""
    L = state["L_cap_gpu_h"]
    batches = item_terms(state, "batches", _batch_excess)
    gpu = _fold(map(_first, batches), 0.)
    ph_gpu = _fold(filter(_present, map(_second, batches)), 0.)
    ph_cpu = _fold(filter(_present, map(_third, batches)), 0.)
    from ..observations.ledger import KEY
    obligations = item_terms(state, "obligations", _obligation_excess, L)
    observations = item_terms(state, KEY, _observation_excess, optional=True)
    gpu = _fold(map(_first, observations), _fold(map(_first, obligations), gpu))
    ph_evaluation = _fold(filter(_present, map(_second, observations)),
                          _fold(filter(_present, map(_second, obligations)), 0.))
    # L/observation CPU is allocated per GPU-hour at the frozen L thread count (_ph_usage).
    ph_gpu += ph_evaluation
    ph_cpu += ph_evaluation * state.get("ph_L_cpu_threads", 0)
    for canary in state.get("evaluator_canaries", {}).values():
        gpu += sum(max(0., a["charged_gpu_h"] - L) for a in canary["attempts"])
    for item in state.get("ph_auxiliary_costs", {}).values():
        if item.get("status") == "charged" and "reserved_gpu_h" in item:
            over_gpu = max(0., item["gpu_h"] - item["reserved_gpu_h"])
            gpu += over_gpu
            ph_gpu += over_gpu
            ph_cpu += max(0., item["cpu_core_h"] - item.get("reserved_cpu_core_h", item["cpu_core_h"]))
        overrun = item.get("unreserved_overrun") or {}
        gpu += overrun.get("gpu_h", 0.)
        ph_gpu += overrun.get("gpu_h", 0.)
        ph_cpu += overrun.get("cpu_core_h", 0.)
    return {"gpu_h": gpu, "ph_gpu_h": ph_gpu, "ph_cpu_core_h": ph_cpu}


def _batch_excess(batch):
    over = max(0., batch["charged_gpu_h"] - batch["cap_gpu_h"])
    if 'cpu_cap_core_h' not in batch:
        return over, None, None
    return over, over, max(0., batch.get("charged_cpu_core_h", 0.) - batch.get("cpu_cap_core_h", float("inf")))


def _obligation_excess(obs, cap):
    reserve = obs.get("attempt_reserve_gpu_h", cap)  # _obligation_attempt_reserve
    over = sum(max(0., a["charged_gpu_h"] - reserve) for a in obs["attempts"])
    return over, (over if obs.get("cost_lane") == "ph" else None)


def _observation_excess(obs):
    over = sum(max(0., a["charged_gpu_h"] - obs["attempt_cap_gpu_h"]) for a in obs["attempts"])
    return over, (over if obs.get("cost_lane") == "ph" else None)


def _ph_reserved(record):
    return record["reserved_gpu_h"] if record.get("cost_lane") == "ph" else None


def _ph_spent_plus_reserved(record):
    if record.get("cost_lane") != "ph":
        return None
    return record["reserved_gpu_h"] + sum(a["charged_gpu_h"] for a in record["attempts"])


def shared_goal_budget(limits):
    """Explicit shared campaign budget; otherwise the frozen pilot semantics (protected pH reservation) apply."""
    return (limits or {}).get("scope") == "campaign"


def _protected(state, usage=None):
    ph = state.get("ph_limits")
    if not ph or shared_goal_budget(ph) or state.get("ph_reservation_release"):
        return 0.
    usage = usage or _ph_usage(state)
    return max(0., ph["gpu_h"] - usage["gpu_h"])


@_reads_only
def _ph_commitment(state) -> dict:
    """pH-lane reservations not yet settled (the part a new commitment can grow)."""
    if not state.get("ph_limits"):
        return {"gpu_h": 0., "cpu_core_h": 0.}
    batches = [b for b in state["batches"].values() if 'cpu_cap_core_h' in b
               and not b["batch_sealed"]]
    native = sum(max(0., b["cap_gpu_h"] - b["charged_gpu_h"]) for b in batches)
    native_cpu = sum(max(0., b["cpu_cap_core_h"] - b.get("charged_cpu_core_h", 0.)) for b in batches)
    unfilled = sum(max(0, state["rounds"][rid]["quota"] - len(state["rounds"][rid]["admitted"]))
                   * state["L_cap_gpu_h"] * MAX_ATTEMPTS
                   for b in state["batches"].values() if 'cpu_cap_core_h' in b
                   for rid in b["round_ids"] if not state["rounds"][rid]["tranche_sealed"])
    from ..observations.ledger import KEY
    evaluation = sum(filter(_present, item_terms(state, "obligations", _ph_reserved)))
    evaluation += sum(filter(_present, item_terms(state, KEY, _ph_reserved, optional=True)))
    # Admitting a committed calibration repeat moves its amount from pending to an
    # observation reservation, so the admission is never a *new* pH commitment.
    evaluation += _calibration_pending(state)
    aux = [x for x in state.get("ph_auxiliary_costs", {}).values() if x.get("status") == "reserved"]
    return {"gpu_h": native + unfilled + evaluation + sum(x["gpu_h"] for x in aux),
            "cpu_core_h": native_cpu + (unfilled + evaluation) * state["ph_L_cpu_threads"]
            + sum(x["cpu_core_h"] for x in aux)}


@_reads_only
def _budget_view(state) -> dict:
    usage = _ph_usage(state) if state.get("ph_limits") else {"gpu_h": 0., "cpu_core_h": 0.}
    excess = _overrun_excess(state)
    reserved, protected = _reserved(state), _protected(state, usage)
    return {"usage": usage, "excess": excess, "commitment": reserved + protected, "protected": protected,
            "real": state["spent_gpu_h"] + reserved + protected,
            "ph_commitment": _ph_commitment(state),
            "ph_lease_usage": {"gpu_h": usage["gpu_h"] - excess["ph_gpu_h"],
                               "cpu_core_h": usage["cpu_core_h"] - excess["ph_cpu_core_h"]}}


class _CampaignCeilingExceeded(ValueError):
    def __init__(self, available, required):
        self.available = available
        self.required = required
        super().__init__(self.explanation())

    def explanation(self, generation=None):
        parts = (f"generation {generation:.6g} + evaluation {self.required - generation:.6g} = "
                 if generation is not None else "required ")
        return (f"Campaign ceiling (GPU-h): {parts}{self.required:.6g}, available {self.available:.6g}, "
                f"short {self.required - self.available:.6g}")


@_reads_only
def _check_budget(state, before: dict | None = None):
    """Commitment invariant; with ``before`` also the no-new-commitment-past-ceiling rule.

    State-only: spent + reservations + protected pH - recorded overrun excess must
    fit the ceiling (and the pH lease usage its bounded reservation). A mutation
    may record any measured charge (never rejected after the fact), but once the
    real spend including overruns reaches a ceiling it may not add commitments.
    """
    view = _budget_view(state)
    ph = state.get("ph_limits")
    if ph:
        for key in ("gpu_h", "cpu_core_h"):
            if view["ph_lease_usage"][key] > ph[key] + EPS:
                raise ValueError("pH commitment exceeds its bounded reservation")
            if (before is not None and view["usage"][key] > ph[key] + EPS
                    and view["ph_commitment"][key] > before["ph_commitment"][key] + EPS):
                raise ValueError("pH commitment exceeds its bounded reservation (recorded overrun "
                                 "consumed the remaining pH allocation)")
    exceeds_commitment = view["real"] - view["excess"]["gpu_h"] > state["total_gpu_h"] + EPS
    adds_past_ceiling = (before is not None and view["real"] > state["total_gpu_h"] + EPS
                         and view["commitment"] > before["commitment"] + EPS)
    if exceeds_commitment or adds_past_ceiling:
        if before is None:
            raise ValueError("Campaign ceiling cannot cover work plus mandatory L/retry reservation")
        raise _CampaignCeilingExceeded(state["total_gpu_h"] - before["real"], view["real"] - before["real"])


def _readmit_administrative_retry(state, locate, *, retry_gpu_h: float, transaction: str) -> bool:
    """Price an administrative interrupt's retry as a new commitment.

    The caller has already settled the attempt: its measured cost is charged and this
    attempt's reservation released. Restoring the retry reservation is new work, so it is
    checked against that *settled* state with the common ceiling rule and the pH yield
    to core work, exactly like any other admission (checking it against the pre-settlement
    state would let a retry through after a recorded overrun, and rejecting it inside
    ``_mutate`` would roll back the measured charge). True: the reservation is restored on ``state``,
    together with the pH yield if one was needed. False: nothing is reserved. The charge
    stays recorded either way; ``locate(state)`` returns the record being retried.

    The trial is a savepoint (``ledger_store.savepoint``): on the ledger state it changes the records in
    place and puts back only what it touched when refused. Callers read the retried record again through
    ``locate`` after True; after False the state, and every item object a caller holds, is as before.
    """
    settled = _budget_view(state)
    with savepoint(state) as (trial, undo):
        locate(trial)["reserved_gpu_h"] += retry_gpu_h
        try:
            _check_budget(trial, settled)
        except ValueError as exc:
            if TrancheLedger._yield_ph_to_core(trial, settled, transaction=transaction, refusal=str(exc)) is None:
                undo()
                return False
    return True

@_reads_only
def _ph_usage(state):
    """Committed + spent, counting a shared L only in its original owning lane."""
    batches = [b for b in state["batches"].values() if 'cpu_cap_core_h' in b]
    native = sum(b["charged_gpu_h"] if b["batch_sealed"] else max(b["charged_gpu_h"], b["cap_gpu_h"])
                 for b in batches)
    unfilled = sum(max(0, state["rounds"][rid]["quota"] - len(state["rounds"][rid]["admitted"]))
                   * state["L_cap_gpu_h"] * MAX_ATTEMPTS for b in batches for rid in b["round_ids"]
                   if not state["rounds"][rid]["tranche_sealed"])
    from ..observations.ledger import KEY
    evaluation = sum(filter(_present, item_terms(state, "obligations", _ph_spent_plus_reserved)))
    # Advisory observations of pH-lane molecules and controller
    # calibration observations are pH-lane work: reservation + charges.
    evaluation += sum(filter(_present, item_terms(state, KEY, _ph_spent_plus_reserved, optional=True)))
    cpu = sum(b.get("charged_cpu_core_h", 0.) if b["batch_sealed"]
              else max(b.get("charged_cpu_core_h", 0.), b["cpu_cap_core_h"]) for b in batches)
    # Calibration repeats committed by reserved blocks but not yet admitted;
    # admitted repeats are pH observation records counted just above (never twice).
    evaluation += _calibration_pending(state)
    # Native CPU work occupying a GPU worker and L's allocated CPU interval are
    # disjoint charges. Neither is a measurement of process CPU utilization.
    if state.get("ph_limits"):
        cpu += (unfilled + evaluation) * state["ph_L_cpu_threads"]
    auxiliaries = state.get("ph_auxiliary_costs", {}).values()
    return {"gpu_h": native + unfilled + evaluation + sum(x["gpu_h"] for x in auxiliaries),
            "cpu_core_h": cpu + sum(x["cpu_core_h"] for x in auxiliaries)}


NEVER_STARTED_ABSENCE = frozenset({"never_dispatched", "raised_before_process_creation", "dispatch_returned_none"})


def never_started(batch) -> bool:
    """An approved member that provably never ran (no process, no output, no charge).

    Such a released/cancelled paired block neither holds its comparison group,
    a Stage A/B slot nor pH evidence; its group may be reserved again."""
    release = batch.get("release") or {}
    return (batch.get("dispatch_state") in {"released_unstarted", "cancelled"}
            and (batch["dispatch_state"] == "cancelled" or release.get("process_absence") in NEVER_STARTED_ABSENCE)
            and not batch.get("final_rows") and not batch.get("paired_inadmissible")
            and not batch.get("invalid_finals") and batch.get("charged_gpu_h", 0.) == 0.)


def unacknowledged_overruns(state) -> list[str]:
    return sorted(k for k, v in (state.get("lease_overruns") or {}).items() if not v.get("acknowledged"))


def blocking_overruns(state) -> list[str]:
    """Only an explicitly frozen ``operator_acknowledgement`` policy requires manual acknowledgement."""
    return (unacknowledged_overruns(state)
            if state['lease_overrun_policy'] == 'operator_acknowledgement' else [])


def _record_overrun(state, key, *, kind, subject, lane, cap, charged, unit="gpu_h", reason):
    """Record measured excess independently of the frozen continuation policy."""
    store = state.setdefault("lease_overruns", {})
    entry = store.get(key)
    record = {"kind": kind, "subject": subject, "lane": lane, "unit": unit, "cap": cap, "charged": charged,
              "excess": max(0., charged - cap), "reason": reason}
    if entry is None:
        store[key] = {**record, "recorded_at": time.time(), "acknowledged": None}
    elif entry.get("charged") != charged:
        entry.update(record)


def drain_complete(barrier) -> bool:
    """Nothing left to drain: no outstanding committed L and no safety term open.

    The barrier keeps the safety flag ``blocks_planning`` separate from
    ``outstanding_L``. Callers that mean "has the admitted work finished?" (a
    fixed-qualification exit, the allocation cutoff, a qualification loop) ask
    this; callers that mean "may new generation start?" ask ``blocks_planning``.
    """
    return not (barrier.get("outstanding_L") or barrier.get("blocks_planning"))


def generation_block_reason(state) -> str | None:
    """Why new generation (reservation, dispatch, extension, pH preparation) is refused now."""
    if (state.get("allocation_accounting") or {}).get("status", "active") != "active":
        return "allocation_paused"
    if state["evaluator_health"] != "healthy":
        return f"evaluator_health={state['evaluator_health']}"
    pending = blocking_overruns(state)
    if pending:
        return "lease_overrun_unacknowledged: " + ", ".join(pending[:4]) + (" ..." if len(pending) > 4 else "")
    view = _budget_view(state)
    if view['real'] > state['total_gpu_h'] + EPS:
        return 'campaign_gpu_budget_exceeded'
    if state.get('ph_limits') and view['usage']['cpu_core_h'] > state['ph_limits']['cpu_core_h'] + EPS:
        return 'campaign_cpu_budget_exceeded'
    return None


def _violation_summary(state) -> str | None:
    pending = blocking_overruns(state)
    if not pending:
        return None
    store = state["lease_overruns"]
    return "lease_overrun_unacknowledged: " + "; ".join(store[k]["reason"] for k in pending[:4])


def _obligation_tags(obligation) -> tuple:
    status = obligation["status"]
    tags = ("status", status),
    if status in ACTIVE_OBLIGATION_STATUSES:
        tags += "active",
    elif status == "incomplete" and not obligation["quarantined"]:
        tags += "unquarantined_incomplete",
    return tags


#: Store.evidence: (batch id, tracked?) -> (tranche size, [the batch, its rounds, its obligations], evidence).
#: Kept only for a store's state or its current view: a view never changes an object (a commit makes new
#: ones), and the state changes one in place only in a mutation, which marks it as touched.
_EVIDENCE_MEMBERS = ("batches", "rounds", "obligations")


def _evidence(state, batch_id) -> dict:
    """``_launch_evidence_scan``, kept per launch while the objects it reads stay the same."""
    def scan():
        with read_only(state):
            return TrancheLedger._launch_evidence_scan(state, batch_id)
    store = shared_members(state, _EVIDENCE_MEMBERS)
    if store is None:
        return scan()
    batches, rounds, obligations = (dict.__getitem__(state, name) for name in _EVIDENCE_MEMBERS)
    batch = dict.__getitem__(batches, batch_id)
    t = getattr(state, "_t", None)
    if t is not None:
        touched = t.touched
        if (any(touched.get(name) is ALL or name in t.replaced or name in t.orders for name in _EVIDENCE_MEMBERS)
                or batch_id in touched.get("batches", ())
                or not touched.get("rounds", set()).isdisjoint(batch["round_ids"])
                or not touched.get("obligations", set()).isdisjoint(batch["observation_ids"])):
            return scan()
    size = dict.get(state, "evaluation_tranche_size", TRANCHE_SIZE)
    deps = [batch, *[dict.get(rounds, rid) for rid in batch["round_ids"]],
            *[dict.get(obligations, oid) for oid in batch["observation_ids"]]]
    key = (batch_id, t is not None)
    memo = store.evidence
    kept = memo.get(key)
    if kept is not None and kept[0] == size and len(kept[1]) == len(deps) and all(map(operator.is_, kept[1], deps)):
        if os.environ.get(REUSE_CHECK_ENV) and scan() != kept[2]:
            raise AssertionError("kept launch evidence differs from the full scan")
        return kept[2]
    evidence = scan()
    memo[key] = (size, deps, evidence)  # replaces the entry of an older batch object
    return evidence


class TrancheLedger:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / "sequence_tranches.json"
        self.lock = self.root / "sequence_tranches.lock"
        self.events_path = self.root / EVENTS_FILE
        self._origin = None
        # The committed state, views and lease views of this ledger, shared by every instance of the process.
        self.store = store_for(self.path)

    def initialize(self, *, total_gpu_h: float, L_cap_gpu_h: float, target_profile_sha256: str,
                   evaluator_profile_sha256: str, evaluation_tranche_size: int = TRANCHE_SIZE,
                   evaluation_policy_sha256: str | None = None, lease_overrun_policy: str | None = None,
                   evaluation_reservation: str | None = None, evaluation_tail_policy: str = "automatic") -> dict:
        total, cap = _amount(total_gpu_h, positive=True), _amount(L_cap_gpu_h, positive=True)
        require_digest(target_profile_sha256)
        require_digest(evaluator_profile_sha256)
        size = _count(evaluation_tranche_size)
        if lease_overrun_policy not in {None, 'budget_only', 'operator_acknowledgement'}:
            raise ValueError('Unknown lease_overrun_policy')
        origin = archive_uuid(self.root, create=True)
        config = {"archive_id": origin, "total_gpu_h": total, "L_cap_gpu_h": cap,
                  "target_profile_sha256": target_profile_sha256,
                  "evaluator_profile_sha256": evaluator_profile_sha256}
        if evaluation_policy_sha256 is not None:
            config['evaluation_policy_sha256'] = require_digest(evaluation_policy_sha256)
        if evaluation_tail_policy not in ("automatic", "supervisor"):
            raise ValueError("Unknown evaluation_tail_policy")
        if evaluation_reservation not in {None, "cap", "measured"}:
            raise ValueError("Unknown evaluation_reservation")
        # Absent for the default (cap) mode, so existing ledgers resume unchanged.
        reservation = "measured" if evaluation_reservation == "measured" else None
        with exclusive_lock(self.lock):
            if self.path.exists():
                state = self._read()
                if (state.get('evaluation_policy_sha256') != evaluation_policy_sha256
                        or state.get("evaluation_tail_policy", "automatic") != evaluation_tail_policy
                        or state.get("L_reservation") != reservation
                        or (lease_overrun_policy is not None and
                            state['lease_overrun_policy'] != lease_overrun_policy)
                        or state["evaluation_tranche_size"] != size
                        or any(state[k] != v for k, v in config.items())):
                    from ..identity import ResumeConfigurationChanged
                    raise ResumeConfigurationChanged(  # deterministic start failure
                        "Cannot change frozen campaign/tranche configuration on resume")
            else:
                state = {"schema": LEDGER_SCHEMA, **config, **({"L_reservation": reservation} if reservation else {}),
                         **({"evaluation_tail_policy": "supervisor"} if evaluation_tail_policy == "supervisor" else {}),
                         "evaluation_tranche_size": size, "revision": 0,
                         "lease_overrun_policy": lease_overrun_policy or 'budget_only',
                         "spent_gpu_h": 0., "batches": {}, "rounds": {}, "claims": {},
                         "obligations": {}, "requests": {}, "evaluator_health": "unqualified",
                         "resource_violation": None, "lease_overruns": {},
                         "storage": self._storage_descriptor()}
                try:
                    (self.root / JOURNAL_FILE).unlink()  # a new ledger starts without journal lines
                except FileNotFoundError:
                    pass
                _durable_write(self.path, _encode(state))
        return state


    @staticmethod
    def _storage_descriptor(version=STORAGE_VERSION):
        """Version 3 adds the journal; version 2 (snapshot only) is read and upgraded by its first commit."""
        return {"version": version, "encoding": "canonical_compact_json", "events": EVENTS_FILE,
                "blobs": BLOB_DIR,
                "obligation_frozen_input": FROZEN_ROW_REFERENCE,
                **({"journal": JOURNAL_FILE} if version >= 3 else {})}

    def _validate_identity(self, state):
        """Full reads and lease views accept the same committed archive origin."""
        if not isinstance(state, dict) or state.get("schema") != LEDGER_SCHEMA:
            raise ValueError("Unknown tranche ledger schema")
        _validate_current_storage(state)
        if self._origin is None:
            self._origin = archive_uuid(self.root)
        if self._origin != state["archive_id"]:
            raise ValueError("Ledger/archive origin mismatch")

    def _validate_loaded(self, state, changed=None):
        """What a load (``changed`` None) or a fold of another process's commits is checked for."""
        self._validate_identity(state)
        _validate_stored_inputs(state, changed)

    def _sync(self, *, writer=False):
        """Bring this process's committed state up to the files (caller holds ``store.lock``)."""
        self.store.sync(self._validate_loaded, writer=writer)

    def _load(self):
        with self.store.lock:
            self._sync()
            raw = self.store.committed_text()
        state = json.loads(raw)
        self._validate_identity(state)
        _validate_stored_inputs(state)
        _prepare_loaded(state)
        return raw, state

    def _read(self):
        return self._load()[1]

    def read(self):
        """A private copy of the committed state (the caller may change it)."""
        # A shared lock lets concurrent readers proceed without serializing on each other.
        # An I/O error is a retryable StorageWriteError (an OSError).
        with storage_write("tranche ledger read"), _shared_lock(self.lock):
            return self._read()

    def _read_view(self):
        """Borrow the committed state for audited read-only consumers.

        One view is shared by every reader of the process and rebuilt from what each commit changed.
        Never modify it or put its mutable children into owned output (use ``read()`` for that)."""
        store = self.store
        with storage_write("tranche ledger read"):
            if store.stale():  # another process committed: fold it under the shared lock
                with _shared_lock(self.lock), store.lock:
                    self._sync()
                    return store.read_view(self._prepare_view)
            with store.lock:
                self._sync()
                return store.read_view(self._prepare_view)

    def _prepare_view(self, state, changed):
        self._validate_loaded(state, changed)
        return _prepare_view(state)

    def scheduler_state(self):
        """Both meter views from one current committed read; no execution authority."""
        state = self._read_view()
        return self._barrier(state), self._queue_state(state, time.time())

    def native_cpu_resources(self):
        """Owned resource-only projection from the cached committed ledger view."""
        return {bid: {"native_resource": "cpu", "native_cpu_threads": batch["native_cpu_threads"]}
                for bid, batch in self._read_view()["batches"].items()
                if batch.get("native_resource") == "cpu"}

    def _append_events(self, rows) -> None:
        if not rows:
            return
        with self.events_path.open("a") as handle:
            handle.write("".join(_encode(row) + "\n" for row in rows))
            handle.flush()
            os.fsync(handle.fileno())

    def events(self) -> list[dict]:
        """Committed history from the current append-only event log.

        A crash between an event append and the state replace leaves an
        uncommitted event; per revision the last logged event wins and events
        beyond the committed revision are ignored."""
        return committed_events(self.root, self._read_view())


    def _keep_lease_views(self, identity, revision: int, views: dict) -> tuple:
        """Store committed lease views unless a newer revision is already stored; return the newest.

        A reader that opened an older revision and finished parsing it after a
        newer one was stored must not roll the views back (they are the fallback of a failed read)."""
        return self.store.keep_lease_views(identity, revision, views)

    def lease(self, batch_id: str) -> dict:
        """The committed lease of ``batch_id`` for watchers and supervision, from the ledger itself.

        One source, no per-lease copies. Writers replace the snapshot atomically and only append to the
        journal under the exclusive lock, so reading both without any lock sees one committed revision
        and a reader never waits for the lock. The views are shared by every reader of this process: a
        commit of this process stores its own views (``_mutate``), so the files are normally read only
        at a first read or after a commit by another process (an operator command; also when a read
        falls between a commit's append and its views, or after a commit whose append landed but
        reported an error), and an older revision never replaces a newer one. If a read fails, the newest
        good view stays in force (its cap and expiry are still enforced; a newer stop or extension
        reaches the watcher once a read succeeds); with no good view of ``batch_id`` the error
        propagates, and the watcher stops its worker."""
        store = self.store
        try:
            cached = store.lease_cache
            if cached is None or cached[0] != store.files_key():
                state, info = read_folded(self.path)
                self._validate_identity(state)
                cached = self._keep_lease_views(info["key"], state["revision"], _lease_views(state))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            cached = store.lease_cache
            if cached is None or batch_id not in cached[2]:
                raise
        if batch_id not in cached[2]:
            raise ValueError(f"No lease for batch {batch_id}")
        return dict(cached[2][batch_id])

    def _detach_result(self, result):
        """``result`` without containers shared with the kept state; if it cannot be copied, the kept state is
        dropped instead (the next access loads the files) and ``result`` is returned as it is."""
        try:
            return _detached(result)
        except Exception:  # noqa: BLE001 - any uncopyable result: give up the kept state, not the commit
            self.store.invalidate()
            return result

    def _mutate(self, event: str, payload: dict, fn: Callable):
        """Apply ``fn`` to the committed state under the exclusive lock and commit it.

        The state is this process's committed state, kept in memory (``ledger_store``) and brought up to
        any other process's commits first. ``fn`` changes it in place; the commit journals only the
        members and items it touched and changed, and a failure undoes them. The result is returned as a
        copy, so nothing a caller keeps can alias the kept state."""
        store = self.store
        # Taking the lock is ledger storage too (a transient error is
        # retried), as in read().
        with storage_write("tranche ledger lock"), exclusive_lock(self.lock), store.lock:
            with storage_write("tranche ledger read"):  # Retried, as read()
                self._sync(writer=True)
            state = store.begin()
            try:
                _prepare_loaded(state)
                before = _budget_view(state)
                result = fn(state)
                try:
                    _check_budget(state, before)
                except ValueError as exc:
                    # Core work refused only by the unused pH reservation takes it (yield_to_core).
                    if self._yield_ph_to_core(state, before, transaction=event, refusal=str(exc)) is None:
                        raise ReservationRejected(str(exc)) from exc
                # A successful evaluation claim always appends an attempt.
                ops = store.collect()
            except BaseException:
                store.rollback()
                raise
            if not ops and event != "claim_evaluation":
                store.finish()  # nothing changed: no new revision
                return self._detach_result(result)
            with storage_write("tranche ledger commit"):
                key = store.commit(
                    ops, event=event, descriptor=self._storage_descriptor(),
                    append_events=lambda revision: self._append_events(
                        [{"revision": revision, "event": event, "time": time.time(), "payload": payload}]))
            if key is not None:
                # The lease views of the revision just committed, under the files' identity, so this
                # process's watchers need no read of their own for its commits.
                self._keep_lease_views(key, state["revision"], _lease_views(state))
            return self._detach_result(result)

    def initialize_unverified_evaluator(self, *, profile_sha256: str):
        """Developer start: runnable declared evaluator, explicitly not GPU certification.

        Never clear an observed outage/degradation on restart. Every completed L
        still verifies actual evaluator identity and the normal health checks.
        """
        require_digest(profile_sha256)
        def apply(state):
            if state["evaluator_health"] == "unqualified":
                state["evaluator_health"] = "healthy"
            return state["evaluator_health"]
        return self._mutate("evaluator_health", {"profile_sha256": profile_sha256,
                            "certification": "not_requested"}, apply)

    def qualify_evaluator(self, *, receipt_sha256: str, healthy: bool):
        """Startup qualification from a (static) evaluator report.

        A runtime outage (``degraded``) is *not* cleared by re-reading the
        startup report on restart; only a verified live L or evaluator canary
        restores health. Unqualified/outage/healthy states take the report.
        """
        require_digest(receipt_sha256)
        if not isinstance(healthy, bool):
            raise ValueError("Evaluator health must be boolean")
        def apply(state):
            if state["evaluator_health"] == "degraded" and healthy:
                degraded = state.get("evaluator_degraded") or {}
                if degraded.get("static_requalification_receipt") != receipt_sha256:
                    state["evaluator_degraded"] = {**degraded, "static_requalification_receipt": receipt_sha256,
                        "static_requalification": "recorded; a live L or canary success is required"}
                return state["evaluator_health"]
            state.update(evaluator_health="healthy" if healthy else "outage",
                         evaluator_failure_streak=0, evaluator_degraded=None)
            return state["evaluator_health"]
        return self._mutate("evaluator_health", {"receipt_sha256": receipt_sha256, "healthy": healthy}, apply)

    def configure_evaluator_outage(self, *, consecutive_failures: int, source: str):
        """Evaluator-outage threshold: consecutive infrastructure L failures before new generation stops."""
        _count(consecutive_failures)
        policy = {"consecutive_infrastructure_failures": consecutive_failures, "source": source}
        def apply(state):
            if state.get("evaluator_outage_policy") not in (None, policy):
                raise ValueError("Cannot change frozen evaluator outage policy")
            state["evaluator_outage_policy"] = policy
        self._mutate("configure_evaluator_outage", policy, apply)

    def configure_ph(self, limits: dict, *, L_cpu_threads: int):
        _count(L_cpu_threads)
        numeric = {"gpu_h", "cpu_core_h", "total_cpu_core_h", "max_gpu_fraction"}
        shared = shared_goal_budget(limits)
        if set(limits) != numeric | ({"scope"} if shared else set()):
            raise ValueError("Explicit pH/campaign GPU and CPU ceilings required")
        for key in numeric:
            _amount(limits[key], positive=True)
        def apply(state):
            if shared and (limits["max_gpu_fraction"] != 1 or limits["gpu_h"] != state["total_gpu_h"]
                           or limits["cpu_core_h"] != limits["total_cpu_core_h"]):
                raise ValueError("Shared goal budget must use the unchanged whole-campaign ceilings")
            if not shared and limits["max_gpu_fraction"] > PH_MAX_GPU_FRACTION + 1e-12:
                raise ValueError(f"pH reservation fraction exceeds the {PH_MAX_GPU_FRACTION} worker GPU contract")
            if limits["gpu_h"] > state["total_gpu_h"] * limits["max_gpu_fraction"] + 1e-10:
                raise ValueError("pH allocation exceeds declared campaign fraction")
            if limits["cpu_core_h"] > limits["total_cpu_core_h"]:
                raise ValueError("pH CPU reservation exceeds total CPU ceiling")
            if state.get("ph_limits") is not None and state["ph_limits"] != limits:
                raise ValueError("Cannot change frozen pH reservation")
            if state.get("ph_L_cpu_threads", L_cpu_threads) != L_cpu_threads:
                raise ValueError("Cannot change frozen L CPU allocation")
            state["ph_limits"] = copy.deepcopy(limits)
            state["ph_L_cpu_threads"] = L_cpu_threads
        self._mutate("configure_ph", limits, apply)

    @staticmethod
    def _release_ph(state, *, request_id, reason, evidence_sha256):
        """Return the unused pH reservation to core work; the pH cap itself never grows."""
        if reason not in PH_RELEASE_REASONS:
            raise ValueError("Unknown pH reservation release reason")
        if not state.get("ph_limits"):
            raise ValueError("pH resource limits not configured")
        if shared_goal_budget(state["ph_limits"]):
            raise ValueError("Shared campaign budget has no protected pH reservation to release")
        previous = state.get("ph_reservation_release")
        if previous is not None:
            return previous
        usage = _ph_usage(state)
        state["ph_reservation_release"] = {
            "request_id": request_id, "reason": reason, "evidence_sha256": evidence_sha256,
            "released_at": time.time(), "released_unused_gpu_h": max(0., state["ph_limits"]["gpu_h"] - usage["gpu_h"]),
            "committed_or_spent_gpu_h": usage["gpu_h"],
            "semantics": "unused protected pH reservation returned; committed pH work keeps its accounting"}
        return state["ph_reservation_release"]

    @staticmethod
    def _yield_ph_to_core(state, before, *, transaction: str, refusal: str):
        """Return the unused pH reservation when it is what refuses this core work.

        Called only where an admission is priced against the campaign ceiling (``_mutate`` and
        the per-action check of ``control_actions.apply_actions``), after
        ``_check_budget(state, before)`` refused it. Returns the release (``yield_to_core``) only if
        * a pH reservation is configured, not yet returned, and part of it is unused (protected);
        * the refused change adds no pH-lane commitment (pH work never takes this path); and
        * the same change passes the ceiling check had that unused part already been returned.
        Otherwise None (an ordinary refusal). No time threshold or idle window. Committed pH work
        keeps its accounting; afterwards no new paired block or preparation is admitted.
        """
        protected = before.get("protected", 0.)
        if not state.get("ph_limits") or state.get("ph_reservation_release") or protected <= EPS:
            return None
        ph = _ph_commitment(state)
        if any(ph[k] > before["ph_commitment"][k] + EPS for k in ph):
            return None
        returned = {**state, "ph_reservation_release": {"reason": "yield_to_core"}}  # protected = 0
        try:
            _check_budget(returned, {**before, "protected": 0., "real": before["real"] - protected,
                                     "commitment": before["commitment"] - protected})
        except ValueError:
            return None  # refused even without the protected amount
        view = _budget_view(state)
        evidence = {"transaction": transaction, "refusal": refusal[:500], "ledger_revision": state["revision"],
                    "total_gpu_h": state["total_gpu_h"], "spent_gpu_h": state["spent_gpu_h"],
                    "real_gpu_h": view["real"], "protected_ph_gpu_h": view["protected"],
                    "real_without_protected_gpu_h": view["real"] - view["protected"]}
        release = TrancheLedger._release_ph(state, request_id="ph_release:yield_to_core", reason="yield_to_core",
                                            evidence_sha256=digest(evidence))
        release["yield_to_core"] = evidence
        return release

    def observe_ph_lane(self, *, unavailable: bool, at: float, reasons=(), max_gap_s: float | None = None):
        """Open, extend or close the recoverable pH-lane unavailability episode.

        The first unavailable observation records ``since``; each later one
        records ``last_observed_at``. Continuity is only proven by sampled
        observations, so when ``max_gap_s`` is given and two consecutive
        unavailable observations are farther apart, the unobserved interval is
        not counted: the episode restarts at the new observation. An available
        observation closes the episode (kept in a bounded history).
        """
        at = float(at)
        if not math.isfinite(at):
            raise ValueError("Lane observation time must be finite")
        reasons = [str(r) for r in reasons][:8]
        def close(state, current, until, why):
            history = state.setdefault("ph_lane_unavailable_history", [])
            history.append({**current, "until": until, "closed_by": why})
            del history[:-16]
            state["ph_lane_unavailable"] = None
        def apply(state):
            current = state.get("ph_lane_unavailable")
            if unavailable:
                if current is not None:
                    last = current.get("last_observed_at", current["since"])
                    if max_gap_s is not None and at - last > max_gap_s:
                        close(state, current, last, "continuity_unproven_observation_gap")
                        current = None
                    else:
                        current.update(last_observed_at=max(at, last),
                                       observations=current.get("observations", 1) + 1, reasons=reasons)
                if current is None:
                    state["ph_lane_unavailable"] = {"since": at, "last_observed_at": at, "observations": 1,
                                                    "reasons": reasons, "class": "recoverable",
                                                    "semantics": "continuously observed unavailable"}
            elif current is not None:
                close(state, current, at, "observed_available")
            return state.get("ph_lane_unavailable")
        return self._mutate("ph_lane_availability", {"unavailable": bool(unavailable), "at": at}, apply)

    @staticmethod
    def _campaign_stop(state, *, request_id, evidence_sha256):
        """Stop new generation: cancel never-started reserved members, keep admitted L.

        Shared by the Supervisor ``stop`` action and the operator POST stop
        (``stop_generation``); admitted L and approved observations still drain.
        """
        state["scientific_stop_requested"] = True
        cancelled = []
        for bid, batch in state["batches"].items():
            batch["stop_requested"] = True
            if batch["dispatch_state"] == "reserved":
                batch.update(batch_sealed=True, dispatch_state="cancelled")
                cancelled.append(bid)
                for rid in batch["round_ids"]:
                    TrancheLedger._seal(state["rounds"][rid], "scientific_stop_before_dispatch")
        ph_release = None
        if state.get("ph_limits") and not shared_goal_budget(state["ph_limits"]):
            ph_release = TrancheLedger._release_ph(state, request_id=request_id, reason="generation_stopped",
                                                   evidence_sha256=evidence_sha256)
        return {"campaign_stop_requested": True, "cancelled_unstarted": cancelled,
                "ph_reservation_release": ph_release}

    def stop_generation(self, *, request_id: str, evidence_sha256: str) -> dict:
        """Operator generation stop (POST): same effect as the Supervisor stop.

        Idempotent per request ID; never an LLM action. The operator receipt digest is
        the evidence (``scripts/tranche_operator.py stop-generation``)."""
        require_digest(evidence_sha256)
        payload = {"evidence_sha256": evidence_sha256}
        def apply(state):
            previous = self._request(state, request_id, payload)
            if previous is not None:
                return previous["response"]
            response = self._campaign_stop(state, request_id=request_id, evidence_sha256=evidence_sha256)
            state["requests"][request_id] = {"payload_sha256": digest(payload), "batch_ids": [],
                                             "response": response}
            return response
        return self._mutate("operator_stop_generation", {"request_id": request_id, **payload}, apply)

    def release_ph_reservation(self, *, request_id: str, reason: str, evidence_sha256: str):
        require_digest(evidence_sha256)
        payload = {"request_id": request_id, "reason": reason, "evidence_sha256": evidence_sha256}
        return self._mutate("ph_reservation_release", payload,
                            lambda state: self._release_ph(state, **payload))

    def charge_ph_auxiliary(self, *, charge_id, gpu_h, cpu_core_h, receipt_sha256, kind: str | None = None,
                            basis: str | None = None):
        """Observed preparation/calibration costs, not per-output cost estimates.

        A measured charge is always recorded (never rejected after the work
        ran). The part that no remaining pH/campaign allocation covers is a
        recorded overrun (``unreserved_overrun`` + per-lease overrun state),
        which, under the ``operator_acknowledgement`` policy, blocks new generation
        until an operator acknowledges it.
        """
        require_digest(receipt_sha256)
        item = {"gpu_h": _amount(gpu_h), "cpu_core_h": _amount(cpu_core_h),
                "receipt_sha256": receipt_sha256, **({"kind": kind} if kind else {}),
                **({"basis": basis} if basis else {})}
        def apply(state):
            if not state.get("ph_limits"):
                raise ValueError("pH resource limits not configured")
            if kind == "calibration":
                # A controller-dispatched repeat is charged by its observation
                # record (observations.ledger.finish); charging it here too would count it twice.
                from ..observations.ledger import records
                from ..proton.tau_calibration import KIND as CALIBRATION_KIND
                subject = charge_id.split(":", 1)[1]
                if (records(state).get(subject) or {}).get("kind") == CALIBRATION_KIND:
                    raise ValueError("Controller-dispatched calibration repeats are charged by their observation "
                                     "record; kind='calibration' charges are for out-of-band calibration only")
            costs = state.setdefault("ph_auxiliary_costs", {})
            if charge_id in costs:
                if {k: v for k, v in costs[charge_id].items() if k != "unreserved_overrun"} != item:
                    raise ValueError("Auxiliary charge replay changed")
                return costs[charge_id]
            costs[charge_id] = dict(item)
            state["spent_gpu_h"] += item["gpu_h"]
            self._settle_unreserved_overrun(state, charge_id)
            return costs[charge_id]
        return self._mutate("ph_auxiliary_cost", {"charge_id": charge_id, **item}, apply)

    @staticmethod
    def _settle_unreserved_overrun(state, charge_id):
        view = _budget_view(state)
        ph = state["ph_limits"]
        gpu = max(0., view["ph_lease_usage"]["gpu_h"] - ph["gpu_h"],
                  view["real"] - view["excess"]["gpu_h"] - state["total_gpu_h"])
        cpu = max(0., view["ph_lease_usage"]["cpu_core_h"] - ph["cpu_core_h"])
        item = state["ph_auxiliary_costs"][charge_id]
        if gpu > EPS or cpu > EPS:
            item["unreserved_overrun"] = {"gpu_h": gpu, "cpu_core_h": cpu}
            _record_overrun(state, f"ph_auxiliary:{charge_id}", kind="ph_auxiliary_unreserved", subject=charge_id,
                            lane="ph", cap=item["gpu_h"] - gpu, charged=item["gpu_h"],
                            reason=f"pH auxiliary charge {charge_id} exceeds the remaining pH/campaign allocation "
                                   f"by {gpu:.6g} GPU-h / {cpu:.6g} CPU core-h")

    def _require_allocation_authority(self, state):
        """Resource admission checks its owner; settlement remains independent."""
        from .allocation_accounting import validate_ledger_authority
        return validate_ledger_authority(self, state)

    def reserve_ph_auxiliary(self, *, charge_id: str, kind: str, job_id: str, gpu_h: float, cpu_core_h: float,
                             receipt_sha256: str, basis: str) -> dict:
        """Reserve a pH auxiliary job before it starts (cannot overrun the pH reservation).

        ``basis`` names the charge basis; CPU-only work outside the worker pool
        reserves ``gpu_h=0`` and its CPU core-hours.
        """
        require_digest(receipt_sha256)
        item = {"status": "reserved", "kind": kind, "job_id": job_id, "gpu_h": _amount(gpu_h),
                "cpu_core_h": _amount(cpu_core_h), "receipt_sha256": receipt_sha256, "basis": basis}
        def apply(state):
            self._require_allocation_authority(state)
            if not state.get("ph_limits"):
                raise ValueError("pH resource limits not configured")
            costs = state.setdefault("ph_auxiliary_costs", {})
            if charge_id in costs:
                if costs[charge_id].get("job_id") != job_id or costs[charge_id].get("receipt_sha256") != receipt_sha256:
                    raise ValueError("Auxiliary charge ID reused for different work")
                return costs[charge_id]
            if state.get("allocation_closed_at") is not None or time.time() >= state.get("allocation_deadline_epoch", float("inf")):
                raise ValueError("Allocation closed; no new auxiliary work")
            if state.get("ph_reservation_release"):
                raise ValueError("pH reservation already returned; no new pH work")
            blocked = generation_block_reason(state)
            if blocked and blocked.startswith("lease_overrun"):
                raise ValueError("Unacknowledged lease overrun blocks new pH work: " + blocked)
            costs[charge_id] = item
            return item
        return self._mutate("ph_auxiliary_reservation", {"charge_id": charge_id, **item}, apply)

    def settle_ph_auxiliary(self, charge_id: str, *, gpu_h: float, cpu_core_h: float, receipt_sha256: str,
                            basis: str) -> dict:
        """Settle a reserved pH auxiliary job to its measured cost (idempotent replay)."""
        gpu, cpu = _amount(gpu_h), _amount(cpu_core_h)
        def apply(state):
            costs = state.get("ph_auxiliary_costs", {})
            item = costs.get(charge_id)
            if item is None or "job_id" not in item:
                raise ValueError("Unknown pH auxiliary reservation")
            if item.get("status") == "charged":
                if (item["gpu_h"], item["cpu_core_h"], item["receipt_sha256"]) != (gpu, cpu, receipt_sha256):
                    raise ValueError("Auxiliary settlement replay changed")
                return item
            if item.get("status") != "reserved":
                raise ValueError("Charge is not an open auxiliary reservation")
            costs[charge_id] = {"status": "charged", "kind": item["kind"], "job_id": item["job_id"],
                                "gpu_h": gpu, "cpu_core_h": cpu, "receipt_sha256": receipt_sha256,
                                "reserved_gpu_h": item["gpu_h"], "reserved_cpu_core_h": item["cpu_core_h"],
                                "basis": basis, **({"reservation_basis": item["basis"]} if item.get("basis") else {})}
            state["spent_gpu_h"] += gpu
            if gpu > item["gpu_h"] + EPS or cpu > item["cpu_core_h"] + EPS:
                _record_overrun(state, f"ph_auxiliary:{charge_id}", kind="ph_auxiliary", subject=charge_id,
                                lane="ph", cap=item["gpu_h"], charged=gpu,
                                reason=f"pH auxiliary job {charge_id} exceeded its reservation "
                                       f"({gpu:.6g}/{item['gpu_h']:.6g} GPU-h, {cpu:.6g}/{item['cpu_core_h']:.6g} CPU core-h)")
            return costs[charge_id]
        return self._mutate("ph_auxiliary_settlement", {"charge_id": charge_id, "gpu_h": gpu, "cpu_core_h": cpu,
                                                        "receipt_sha256": receipt_sha256}, apply)

    def acknowledge_overrun(self, *, keys: list[str], evidence_sha256: str, request_id: str) -> list[str]:
        """Operator receipt: acknowledged overruns stop blocking new generation.

        The measured cost stays charged; budget checks keep counting it."""
        require_digest(evidence_sha256)
        if not keys:
            raise ValueError("Select at least one overrun")
        def apply(state):
            store = state.get("lease_overruns") or {}
            for key in keys:
                if key not in store:
                    raise ValueError(f"Unknown lease overrun: {key}")
                if not store[key].get("acknowledged"):
                    store[key]["acknowledged"] = {"evidence_sha256": evidence_sha256, "request_id": request_id,
                                                  "at": time.time()}
            return sorted(keys)
        return self._mutate("lease_overrun_acknowledged", {"keys": sorted(keys), "evidence_sha256": evidence_sha256,
                                                          "request_id": request_id}, apply)

    @staticmethod
    def paired_contract(state, launch, batch):
        contract = launch.get("paired_contract")
        if contract is None:
            return None
        if not state.get("ph_limits"):
            raise ValueError("Paired work needs a pH reservation")
        if state.get("ph_reservation_release"):
            # The same rule as auxiliary pH work and Stage A preparation; committed
            # blocks still drain.
            raise ValueError("pH reservation already returned ("
                             + str(state["ph_reservation_release"].get("reason")) + "); no new pH work")
        from ..proton.contracts import paired_arms, arm_key
        group = require_digest(contract["comparison_group_id"])
        keys = [arm_key(group, arm) for arm in paired_arms()]
        if contract.get("design_keys") != keys:
            raise ValueError("Paired launch must preserve all eight frozen arms")
        if any(b.get("paired_group_id") == group and not never_started(b) for b in state["batches"].values()):
            raise ValueError("Paired group already reserved; use its existing outbox")
        from ..proton.budget import pilot_budget_receipt
        # Adaptive actions construct their outbox row before attaching the paired
        # contract. Exclude that provisional row from the pre-reservation view.
        before = {**state, "batches": {k: v for k, v in state["batches"].items() if k != batch["candidate_id"]}}
        # The Stage A/B caps are rechecked here, under the same ledger
        # lock as the reservation, against every paired block already reserved.
        receipt = pilot_budget_receipt(before, blocks=1, native_gpu_cap_h=batch["cap_gpu_h"],
                                       native_cpu_cap_core_h=contract["cpu_cap_core_h"], contract=contract)
        stage = receipt.get("stage_admission") or {}
        if not stage.get("allowed", False):
            raise ValueError("Paired block exceeds the Stage A/B caps: "
                             + ", ".join(stage.get("reasons") or ["stage_admission_missing"]))
        if not receipt["admission_possible"]:
            raise ValueError("pH commitment cannot cover the complete paired block")
        batch.update(admission_mode="paired_block", paired_group_id=group,
                     paired_design_keys=keys, paired_contract=contract,
                     pilot_budget_receipt=receipt,
                     cpu_cap_core_h=_amount(contract["cpu_cap_core_h"], positive=True),
                     charged_cpu_core_h=0.)
        return len(keys)

    @staticmethod
    def _request(state, request_id, payload):
        if not isinstance(request_id, str) or not request_id or len(request_id) > 512:
            raise ValueError("Invalid request ID")
        previous = state["requests"].get(request_id)
        if previous is not None:
            if previous["payload_sha256"] != digest(payload):
                raise ValueError("Request ID reused for different work")
            return previous
        return None

    def reserve_wave(self, *, request_id: str, launches: list[dict], families: dict | None = None) -> list[str]:
        """Reserve the *entire* approved bounded wave before any member starts.

        Each member supplies candidate_id, native_cap_gpu_h, lease_expires_at,
        and optionally a proven native_max_outputs. No inferred output
        count from a desired sample count or an unqualified method card.
        """
        payload = {"launches": launches}
        def apply(state):
            self._require_allocation_authority(state)
            old = self._request(state, request_id, payload)
            if old is not None:
                return old["batch_ids"]
            if state["evaluator_health"] != "healthy":
                raise ValueError("Generation requires a qualified healthy evaluator")
            blocked = generation_block_reason(state)
            if blocked:
                raise ValueError("New generation blocked: " + blocked)
            # Only the safety terms refuse a new wave. Rounds still open and
            # L still running on other workers are scheduling state, not a barrier.
            if self._barrier(state)["blocks_planning"]:
                raise ValueError("New launch wave blocked by an unresolved safety condition "
                                 "(evaluator health, unquarantined incomplete L, blocking observation "
                                 "contract or unacknowledged lease overrun)")
            if not launches or len(launches) > 32:
                raise ValueError("Launch wave must contain 1..32 bounded members")
            batch_ids = []
            for launch in launches:
                cid = launch["candidate_id"]
                self._reserve_member(state, launch, request_id=request_id, family=(families or {}).get(cid))
                batch_ids.append(cid)
            state["requests"][request_id] = {"payload_sha256": digest(payload), "batch_ids": batch_ids}
            return batch_ids
        return self._mutate("reserve_wave", {"request_id": request_id, **payload}, apply)

    def _reserve_member(self, state, launch, *, request_id, family, initial_quota=None):
        """Create one new native lease and its first evaluation round in the owning transaction."""
        cid = launch["candidate_id"]
        if not isinstance(cid, str) or not cid or cid in state["batches"]:
            raise ValueError("Duplicate or invalid launch candidate")
        cap = _amount(launch["native_cap_gpu_h"], positive=True)
        expiry = _amount(launch["lease_expires_at"], positive=True)
        now = time.time()
        if expiry <= now:
            raise ValueError("Cannot reserve an expired lease")
        size = evaluation_tranche_size(state)
        outputs = launch.get("native_max_outputs", size)
        if type(outputs) is not int or outputs < 1:
            raise ValueError("native_max_outputs must be a positive integer")
        quota = min(size, outputs, _count(initial_quota) if initial_quota is not None else size)
        source = launch.get("evaluation_source")
        if source not in (None, COMPLEXA_INLINE_SOURCE):
            raise ValueError("Unknown launch evaluation source")
        batch = {"candidate_id": cid, "wave_request_id": request_id,
                 "lease_expires_at": expiry, "lease_set_at": now, "cap_gpu_h": cap, "charged_gpu_h": 0.,
                 "batch_sealed": False, "dispatch_token": None, "dispatch_state": "reserved",
                 "final_rows": [], "invalid_finals": {}, "round_ids": [], "observation_ids": []}
        if family:
            # The method family is recorded outside the replayed request payload.
            batch["method_family"] = family
        if source is not None:
            # Complexa finals judged by Complexa's own launch-pinned AF2 check: no canonical L.
            batch["evaluation_source"] = source
        if 'native_cpu_threads' in launch:
            self.bind_native_cpu_budget(batch, launch['native_cpu_threads'])
        paired_quota = self.paired_contract(state, launch, batch)
        if paired_quota is not None:
            quota = paired_quota
        state["batches"][cid] = batch
        self._new_round(state, cid, f"initial:{cid}", quota)
        return batch

    @staticmethod
    def bind_native_cpu_budget(batch, threads):
        """Reserve native wall-time and allocated CPU cores without reserving a GPU."""
        threads = _count(threads)
        batch.update(native_cpu_threads=threads, cpu_cap_core_h=batch['cap_gpu_h'] * threads,
                     charged_cpu_core_h=0., native_resource='cpu', cap_wall_h=batch['cap_gpu_h'])
        batch['cap_gpu_h'] = 0.

    @staticmethod
    def _new_round(state, batch_id, request_id, quota):
        rid = digest([state["archive_id"], batch_id, request_id])
        if rid in state["rounds"]:
            raise ValueError("Round request already exists for this batch")
        state["rounds"][rid] = {"batch_id": batch_id, "request_id": request_id, "quota": quota,
                               "admitted": [], "tranche_sealed": False, "seal_reason": None}
        if measured_reservation(state):
            _set_round_reserve(state, state["rounds"][rid])
        if inline_evaluated(state["batches"][batch_id]):
            state["rounds"][rid]["attempt_reserve_gpu_h"] = 0.  # its finals launch no L
        state["batches"][batch_id]["round_ids"].append(rid)
        return rid

    @staticmethod
    def _undispatchable(state, batch, now):
        """Reason an approved, never-started member can no longer start; None if it may."""
        if batch.get("stop_requested") or state.get("scientific_stop_requested"):
            return "scientific_stop_before_dispatch"
        if "lease_set_at" not in batch and batch["lease_expires_at"] <= now:
            # A lease without lease_set_at counts queue time and can expire queued;
            # a lease with lease_set_at starts its clock at dispatch.
            return "lease_expired_before_dispatch"
        return None

    @staticmethod
    def _release(state, batch, *, reason, process_absence):
        """Close a member that never produced a tracked process: refund, seal, keep a reason.

        No retry is implied, so a possible untracked process can never be duplicated."""
        released_at = time.time()
        batch.update(batch_sealed=True, dispatch_state="released_unstarted",
                     release={"reason": reason, "process_absence": process_absence, "released_at": released_at,
                              "refunded_native_gpu_h": max(0., batch["cap_gpu_h"] - batch["charged_gpu_h"]),
                              "charged_gpu_h": batch["charged_gpu_h"],
                              **({"charged_cpu_core_h": batch["charged_cpu_core_h"],
                                  "refunded_native_cpu_core_h": max(0., batch["cpu_cap_core_h"] - batch["charged_cpu_core_h"])}
                                 if "cpu_cap_core_h" in batch else {}),
                              # How long the approved launch waited in the queue.
                              **({"queue_wait_s": released_at - batch["approved_at"]} if "approved_at" in batch
                                 else {})})
        for rid in batch["round_ids"]:
            TrancheLedger._seal(state["rounds"][rid], "released_unstarted:" + reason)

    def release_undispatchable(self, *, now: float | None = None) -> dict:
        """Expired-lease/stopped reserved members cannot hold the barrier forever."""
        now = time.time() if now is None else float(now)
        state = self._read_view()
        due = {bid: self._undispatchable(state, b, now) for bid, b in state["batches"].items()
               if b["dispatch_state"] == "reserved" and not b["batch_sealed"]}
        due = {bid: reason for bid, reason in due.items() if reason}
        if not due:
            return {}
        def apply(state):
            released = {}
            for bid in due:
                batch = state["batches"][bid]
                reason = (self._undispatchable(state, batch, now)
                          if batch["dispatch_state"] == "reserved" and not batch["batch_sealed"] else None)
                if reason:
                    self._release(state, batch, reason=reason, process_absence="never_dispatched")
                    released[bid] = reason
            return released
        return self._mutate("release_unstarted", {"batches": due, "time": now}, apply)

    def release_unstarted(self, batch_id: str, *, reason: str, process_absence: str, token: str | None = None,
                          cumulative_gpu_h: float | None = None, cumulative_cpu_core_h: float | None = None):
        """Close a reserved member (token=None) or a claimed launch that produced no tracked process.

        An operator release of a claimed launch passes its measured or worst-case
        ``cumulative_gpu_h``; the charge settles in this same mutation, only after the
        claimed state and token validate, and never under a never-started basis (the
        launch was dispatched, and such a basis would free a paired comparison group).
        """
        if not reason or not process_absence:
            raise ValueError("Unstarted release requires a reason and process-absence basis")
        value = None if cumulative_gpu_h is None else _amount(cumulative_gpu_h)
        cpu = None if cumulative_cpu_core_h is None else _amount(cumulative_cpu_core_h)
        if (value is not None or cpu is not None) and (token is None or process_absence in NEVER_STARTED_ABSENCE):
            raise ValueError("Only a claimed launch settles a charge on release, never under a never-started basis")
        def apply(state):
            batch = state["batches"][batch_id]
            if batch["dispatch_state"] == "released_unstarted":
                return batch["release"]
            expected = ("reserved", None) if token is None else ("claimed", token)
            if (batch["dispatch_state"], batch["dispatch_token"]) != expected or batch["batch_sealed"]:
                raise ValueError("Only the matching reserved/claimed unstarted launch can be released")
            if "cpu_cap_core_h" in batch:
                if batch.get('native_resource') == 'cpu' and value not in (None, 0.):
                    raise ValueError("Native CPU release cannot charge GPU hours")
                known_absent = process_absence in NEVER_STARTED_ABSENCE
                settled_cpu = 0. if cpu is None and known_absent else cpu
                if batch.get('native_resource') != 'cpu' and settled_cpu is None:
                    # A native worker recorded without native_resource='cpu' occupied a GPU as well
                    # as CPU cores; keep that recorded resource interpretation on recovery.
                    if value is not None and 'native_cpu_threads' in batch:
                        settled_cpu = value * batch['native_cpu_threads']
                if batch.get('native_resource') == 'cpu' and token is not None and settled_cpu is None:
                    raise ValueError("Claimed CPU release requires cumulative CPU core-hours")
                if settled_cpu is not None:
                    if settled_cpu < batch["charged_cpu_core_h"]:
                        raise ValueError("Native CPU charge decreases")
                    batch["charged_cpu_core_h"] = settled_cpu
                    if settled_cpu > batch["cpu_cap_core_h"] + EPS:
                        _record_overrun(state, f"native_cpu:{batch_id}", kind="native_cpu", subject=batch_id,
                                        lane="ph", unit="cpu_core_h", cap=batch["cpu_cap_core_h"], charged=settled_cpu,
                                        reason=f"Native CPU lease overrun: {batch_id}")
            elif cpu is not None:
                raise ValueError("GPU release cannot settle native CPU hours")
            if value is not None:
                if value < batch["charged_gpu_h"]:
                    raise ValueError("Native charge decreases")
                if value > batch["cap_gpu_h"] + EPS:
                    _record_overrun(state, f"native:{batch_id}", kind="native", subject=batch_id,
                                    lane="ph" if 'cpu_cap_core_h' in batch else "core",
                                    cap=batch["cap_gpu_h"], charged=value, reason=f"Native lease overrun: {batch_id}")
                state["spent_gpu_h"] += value - batch["charged_gpu_h"]
                batch["charged_gpu_h"] = value
            self._release(state, batch, reason=reason, process_absence=process_absence)
            return batch["release"]
        payload = {"batch_id": batch_id, "token": token, "reason": reason, "process_absence": process_absence}
        if value is not None:
            payload["cumulative_gpu_h"] = value
        if cpu is not None:
            payload["cumulative_cpu_core_h"] = cpu
        return self._mutate("release_unstarted", payload, apply)

    def dispatch_generation(self, batch_id: str, *, token: str):
        """Atomic dispatch claim; process-start acknowledgement is a separate receipt."""
        def apply(state):
            self._require_allocation_authority(state)
            batch = state["batches"][batch_id]
            if batch["dispatch_state"] != "reserved" or batch["batch_sealed"]:
                raise ValueError("Generation dispatch already claimed or closed")
            reason = self._undispatchable(state, batch, time.time())
            if reason:
                raise ValueError("Generation cannot start: " + reason)
            blocked = generation_block_reason(state)
            if blocked:
                raise ValueError("Evaluator unavailable or unacknowledged lease overrun; new generation blocked: "
                                 + blocked)
            if not token:
                raise ValueError("Missing dispatch token")
            batch.update(dispatch_state="claimed", dispatch_token=token)
            now = time.time()
            if "lease_set_at" in batch:
                # Waiting in the queue does not consume the lease. The time since
                # the lease was last set (approval or extension) moves the expiry later,
                # so the approved duration starts when the launch is dispatched.
                shift = max(0., now - batch["lease_set_at"])
                batch.update(lease_expires_at=batch["lease_expires_at"] + shift, lease_queue_shift_s=shift)
            if "approved_at" in batch:
                # Queue wait of the approved launch (a lookahead launch waits for a worker).
                if batch.get("native_resource") != "cpu":
                    from .deadline import single_worker_gpu_cap
                    batch["cap_gpu_h"] = single_worker_gpu_cap(
                        batch["cap_gpu_h"], deadline=state.get("allocation_deadline_epoch"), start=now)
                    if batch["cap_gpu_h"] == 0:
                        raise ValueError("No native worker time remains in this allocation")
                batch.update(dispatched_at=now, queue_wait_s=now - batch["approved_at"],
                             lease_remaining_at_dispatch_s=batch["lease_expires_at"] - now)
        self._mutate("dispatch_generation", {"batch_id": batch_id, "token": token}, apply)

    def charge_generation(self, batch_id: str, *, cumulative_gpu_h: float, final: bool = False,
                          cumulative_cpu_core_h: float | None = None, full_launch_evaluation: bool = True):
        """Cumulative charges prevent replay double charging, including empty jobs.

        ``full_launch_evaluation`` is the caller's ``a5x_decision_rules`` switch (``decision_rule_profiles``): when a
        final charge closes the launch, every remaining unique final is queued for canonical L.
        """
        value = _amount(cumulative_gpu_h)
        def apply(state):
            batch = state["batches"][batch_id]
            if batch.get('native_resource') == 'cpu' and value != 0.:
                raise ValueError("Native CPU generation cannot charge GPU hours")
            if value < batch["charged_gpu_h"]:
                raise ValueError("Native charge decreases")
            if value > batch["cap_gpu_h"] + EPS:
                _record_overrun(state, f"native:{batch_id}", kind="native", subject=batch_id,
                                lane="ph" if 'cpu_cap_core_h' in batch else "core",
                                cap=batch["cap_gpu_h"], charged=value, reason=f"Native lease overrun: {batch_id}")
            if batch["batch_sealed"] and value != batch["charged_gpu_h"]:
                raise ValueError("Closed native accounting cannot change")
            state["spent_gpu_h"] += value - batch["charged_gpu_h"]
            batch["charged_gpu_h"] = value
            if 'cpu_cap_core_h' in batch:
                if cumulative_cpu_core_h is None:
                    raise ValueError("Proton generation must settle measured allocated CPU core-hours")
                cpu = _amount(cumulative_cpu_core_h)
                if cpu < batch["charged_cpu_core_h"] or (batch["batch_sealed"] and cpu != batch["charged_cpu_core_h"]):
                    raise ValueError("Native CPU charge decreases or changes after settlement")
                batch["charged_cpu_core_h"] = cpu
                if cpu > batch["cpu_cap_core_h"] + EPS:
                    _record_overrun(state, f"native_cpu:{batch_id}", kind="native_cpu", subject=batch_id, lane="ph",
                                    unit="cpu_core_h", cap=batch["cpu_cap_core_h"], charged=cpu,
                                    reason=f"Native CPU lease overrun: {batch_id}")
            if final:
                batch.update(batch_sealed=True, dispatch_state="closed")
                for rid in batch["round_ids"]:
                    self._seal(state["rounds"][rid], "launch_final_enumeration_closed")
                self._defer_full_launch(state, batch_id, enabled=full_launch_evaluation)
        self._mutate("charge_generation", {"batch_id": batch_id, "cumulative_gpu_h": value,
                     "cumulative_cpu_core_h": cumulative_cpu_core_h, "final": final}, apply)

    @staticmethod
    def _seal(round_, reason):
        if not round_["tranche_sealed"]:
            round_.update(tranche_sealed=True, seal_reason=reason)

    @staticmethod
    def _admit_inline(state, batch, row):
        """A final of an inline-evaluated launch: a closed obligation, no L and no reservation.

        Its measurement is the archived final row itself (``receipt_ref`` = ``source_ref``).
        Only a final whose own AF2 check completed (``inline_evaluation_status`` complete, the
        check of the row's annotation) is evaluated: it claims its molecule when no obligation
        holds it yet and the row itself was annotated as the canonical primary. A final without a
        complete check is recorded as not evaluated (no claim, never primary, no strict credit) and
        launches no L either. Every final gets its own obligation (no tranche quota: nothing is
        reserved or launched).
        """
        molecule = row["molecule_key"]
        oid = digest([state["archive_id"], row["request_key"]])
        if oid in state["obligations"]:
            if state["obligations"][oid]["molecule_key"] != molecule:
                raise ValueError("Observation request key collision across molecules")
            row.update(selection="shared_inline_evaluation", obligation_id=oid)
            return
        status = row.get("inline_evaluation_status", "unmeasured")
        evaluated = status == "complete"
        previous = state["claims"].get(molecule)
        primary = evaluated and previous is None and row.get("inline_canonical_primary", True) is True
        if primary:
            state["claims"][molecule] = oid
        state["obligations"][oid] = {
            "obligation_id": oid, "molecule_key": molecule, "request_key": row["request_key"],
            "source_ref": row["source_ref"], "frozen_input": _obligation_frozen(row["frozen_input"]),
            "round_id": batch["round_ids"][-1], "batch_id": batch["candidate_id"], "status": "complete",
            "attempts": [], "reserved_gpu_h": 0., "evaluation_key": None,
            "receipt_ref": copy.deepcopy(row["source_ref"]), "failure_reason": None, "quarantined": False,
            "canonical_primary": primary, "cost_lane": "core", "queued_at": time.time(),
            "failure_class": None, "evaluation_source": COMPLEXA_INLINE_SOURCE,
            "inline_evaluation_status": status}
        row.update(selection="inline_evaluated" if evaluated else "inline_not_evaluated", obligation_id=oid)
        batch["observation_ids"].append(oid)

    @staticmethod
    def _admit(state, batch, round_, row):
        if inline_evaluated(batch):
            return TrancheLedger._admit_inline(state, batch, row)
        if row.get("inline_evaluation_status") == "complete":
            # The row was judged by Complexa's own AF2 check: a launch without the inline source
            # would queue a canonical L that its evaluation then refuses.
            raise ValueError("A final judged by Complexa's own AF2 check needs an inline-evaluated launch")
        molecule = row["molecule_key"]
        previous = state["claims"].get(molecule)
        paired = batch.get("admission_mode") == "paired_block"
        if paired:
            if row.get("design_key") not in batch["paired_design_keys"]:
                raise ValueError("Unexpected endpoint outside reserved paired block")
            exact = [state["obligations"][oid]
                     for oid in keys_with(state, "obligations", _request_key, row["request_key"])]
            if exact:
                if len(exact) != 1 or exact[0]["molecule_key"] != molecule:
                    raise ValueError("Ambiguous paired evaluation identity")
                oid = exact[0]["obligation_id"]
                if oid not in batch["observation_ids"]:
                    batch["observation_ids"].append(oid)
                row.update(selection="shared_paired_evaluation", obligation_id=oid)
                return
        elif previous is not None:
            primary = state["obligations"][previous]
            if previous not in batch["observation_ids"]:
                batch["observation_ids"].append(previous)
            if primary["request_key"] == row["request_key"]:
                row["selection"] = "shared_primary"
            else:
                row["selection"] = "alternate_pose"
            return
        if round_ is None or round_["tranche_sealed"]:
            row["selection"] = "not_selected"
            return
        oid = digest([state["archive_id"], row["request_key"]])
        lane = "ph" if 'cpu_cap_core_h' in batch else "core"
        reserve = round_.get("attempt_reserve_gpu_h", state["L_cap_gpu_h"])
        if oid in state["obligations"]:
            raise ValueError("Observation request key collision across molecules")
        if previous is None:
            state["claims"][molecule] = oid
        state["obligations"][oid] = {
            "obligation_id": oid, "molecule_key": molecule, "request_key": row["request_key"],
            "source_ref": row["source_ref"], "frozen_input": _obligation_frozen(row["frozen_input"]),
            "round_id": next(r for r in batch["round_ids"] if state["rounds"][r] is round_),
            "batch_id": batch["candidate_id"], "status": "queued", "attempts": [],
            "reserved_gpu_h": MAX_ATTEMPTS * reserve, "evaluation_key": None,
            "receipt_ref": None, "failure_reason": None, "quarantined": False,
            "canonical_primary": previous is None, "cost_lane": lane,
            "queued_at": time.time(), "failure_class": None,
            **({"attempt_reserve_gpu_h": reserve} if measured_reservation(state) else {}),
        }
        row["selection"] = "paired_selected" if paired else "primary_selected"
        row["obligation_id"] = oid
        round_["admitted"].append(oid)
        batch["observation_ids"].append(oid)
        if len(round_["admitted"]) == round_["quota"]:
            TrancheLedger._seal(round_, "quota_reached")

    def offer(self, batch_id: str, *, rows: list[dict]) -> dict:
        """Append valid native finals in emission order. Caller freezes inputs first.

        Each row has source_ref, molecule_key, request_key, ordinal and frozen_input.
        Frozen input must carry content identity; a changing filesystem path alone
        is never a key. Row replay is checked rather than silently overwritten.
        The fingerprint covers the row as offered (embedded target profile), so
        it is the same before and after storage compaction; the stored row
        references its target profile blob.
        """
        prepared = []
        for incoming in rows:
            fingerprint = digest(incoming)
            frozen = incoming["frozen_input"]
            stored = copy.deepcopy({**incoming, "frozen_input": _compact_frozen(self.root, frozen) if isinstance(frozen, dict) else frozen})
            prepared.append((incoming, fingerprint, stored))
        def apply(state):
            batch = state["batches"][batch_id]
            existing = {RecordRef(**x["source_ref"]).key: x for x in batch["final_rows"]}
            ordered = sorted(prepared, key=lambda x: (x[0]["ordinal"], x[0]["frozen_input"]["pose_sha256"],
                                                      RecordRef(**x[0]["source_ref"]).key))
            max_ordinal = max((x["ordinal"] for x in batch["final_rows"]), default=-1)
            for incoming, fingerprint, stored in ordered:
                ref = RecordRef(**incoming["source_ref"])
                require_digest(incoming["molecule_key"])
                require_digest(incoming["request_key"])
                require_digest(incoming["frozen_input"]["pose_sha256"])
                require_digest(incoming["frozen_input"]["reference_sha256"])
                ordinal = incoming["ordinal"]
                if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
                    raise ValueError("Invalid native emission ordinal")
                if ref.key in existing:
                    if existing[ref.key]["input_sha256"] != fingerprint:
                        raise ValueError("Replayed final row changed identity")
                    continue
                if ordinal < max_ordinal:
                    raise ValueError("New final row precedes already frozen emission order")
                max_ordinal = ordinal
                row = {**stored, "input_sha256": fingerprint}
                if batch.get("admission_mode") == "paired_block" and any(
                        r.get("design_key") == row.get("design_key") for r in batch["final_rows"]):
                    raise ValueError("Paired arm emitted multiple final endpoints")
                if row.get("design_key") in batch.get("paired_inadmissible", {}):
                    raise ValueError("Paired arm is recorded inadmissible; it never becomes an L final")
                round_ = state["rounds"][batch["round_ids"][-1]]
                batch["final_rows"].append(row)
                self._admit(state, batch, None if batch["batch_sealed"] else round_, row)
                existing[ref.key] = row
            return self._batch_summary(state, batch_id)
        return self._mutate("offer", {"batch_id": batch_id, "rows_sha256": digest(rows)}, apply)

    def record_paired_inadmissible(self, batch_id: str, *, arms: list[dict]):
        """Over-cap terminal endpoints of a paired block.

        Recorded per design key with the archived source row, reason and native
        receipt hash; never a final row, an L obligation or complete L. A
        recorded arm is terminal, so the block's paired L completeness does not
        wait for a structure that can never exist. Replay must be identical.
        """
        if not arms:
            return None
        entries = {}
        for arm in arms:
            RecordRef(**arm["source_ref"])
            key = require_digest(arm["design_key"])
            reason = arm.get("inadmissible_reason")
            if not isinstance(reason, str) or not reason:
                raise ValueError("Inadmissible paired arm requires its native reason")
            if key in entries:
                raise ValueError("Paired arm recorded inadmissible twice")
            entries[key] = {"source_ref": arm["source_ref"], "inadmissible_reason": reason,
                            "native_receipt_sha256": require_digest(arm["native_receipt_sha256"]),
                            "molecule_key": require_digest(arm["molecule_key"])}
        def apply(state):
            batch = state["batches"][batch_id]
            if batch.get("admission_mode") != "paired_block":
                raise ValueError("Inadmissible arms belong to paired blocks only")
            finals = {r.get("design_key") for r in batch["final_rows"]}
            recorded = batch.setdefault("paired_inadmissible", {})
            for key, entry in entries.items():
                if key not in batch["paired_design_keys"]:
                    raise ValueError("Inadmissible arm outside the reserved paired block")
                if key in finals:
                    raise ValueError("Paired arm has both an L final and an inadmissible endpoint")
                if key in recorded and recorded[key] != entry:
                    raise ValueError("Recorded inadmissible paired arm changed")
                recorded[key] = entry
            return self._batch_summary(state, batch_id)
        return self._mutate("paired_inadmissible", {"batch_id": batch_id, "arms_sha256": digest(entries)}, apply)

    def reject_invalid_final(self, batch_id: str, *, source_ref: dict, reason: str):
        ref = RecordRef(**source_ref)
        if not reason:
            raise ValueError("Invalid final requires a reason")
        payload = {"source_ref": source_ref, "reason": reason}
        def apply(state):
            invalid = state["batches"][batch_id]["invalid_finals"]
            if ref.key in invalid and invalid[ref.key] != payload:
                raise ValueError("Invalid final replay changed")
            invalid[ref.key] = payload
        self._mutate("invalid_final", {"batch_id": batch_id, **payload}, apply)

    @staticmethod
    def _extend_tail(state, batch_id, request_id, quota):
        """The single tranche-tail extension rule (ledger API and Supervisor action)."""
        if state["evaluator_health"] != "healthy" or TrancheLedger._barrier(state)["blocks_planning"]:
            raise TailRejected("barrier_blocked", "Tail admission requires a healthy evaluator and no unresolved "
                                                  "safety condition (incomplete L, blocking contract, lease overrun)",
                               evaluator_health=state["evaluator_health"])
        batch = state["batches"].get(batch_id)
        if batch is None:
            raise TailRejected("unknown_subject", "Unknown batch")
        if batch.get("admission_mode") == "paired_block":
            raise TailRejected("paired_contract", "Paired blocks have no tranche tail extension (no unselected tranche tail)")
        if inline_evaluated(batch):
            raise TailRejected("inline_evaluated_launch", "This launch's finals are judged by Complexa's own AF2 "
                                                           "check; it has no canonical L to extend")
        # An explicit Supervisor request can overlap the preceding sealed round.
        # An open round must keep receiving streamed finals until its own quota is met.
        evidence = TrancheLedger._launch_evidence(state, batch_id)
        if evidence["outstanding_canonical_L"] and state.get("evaluation_tail_policy") != "supervisor":
            raise TailRejected("batch_L_outstanding",
                               "Tail admission requires this batch's committed L drained",
                               batch_id=batch_id, outstanding_canonical_L=evidence["outstanding_canonical_L"],
                               rounds_sealed=evidence["rounds_sealed"],
                               outstanding_obligation_ids=evidence["outstanding_obligation_ids"][:8])
        if not evidence["rounds_sealed"]:
            # A tail round becomes ``round_ids[-1]``, which is the
            # round ``offer`` admits later finals into. Extending a launch that is still
            # streaming would therefore re-point admission at the small tail quota and
            # cut that launch's canonical L below its configured initial quota. Wait for the
            # launch to finish first.
            raise TailRejected("batch_round_open",
                               "Tail admission requires this batch's own round sealed: the launch is still "
                               "emitting finals into it and a tail round would capture them instead",
                               batch_id=batch_id,
                               open_round_ids=[rid for rid in batch["round_ids"]
                                               if not (state["rounds"].get(rid) or {}).get("tranche_sealed")][:8],
                               required_canonical_evaluations=evidence["required_canonical_evaluations"],
                               admitted_canonical_evaluations=evidence["admitted_canonical_evaluations"])
        try:
            rid = TrancheLedger._new_round(state, batch_id, request_id, quota)
        except ValueError as exc:
            raise TailRejected("duplicate_request_id", str(exc)) from exc
        for row in batch["final_rows"]:
            if row["selection"] == "not_selected":
                TrancheLedger._admit(state, batch, state["rounds"][rid], row)
        if batch["batch_sealed"]:
            TrancheLedger._seal(state["rounds"][rid], "launch_final_enumeration_closed")
        return rid

    @staticmethod
    def _defer_tail(state, batch_id, request: dict) -> dict:
        """Record a tail request that waits for this batch's own L to drain
        and its round to seal, instead of rejecting it. ``request`` is either
        ``{"kind": "count", "request_id", "requested"}`` or ``{"kind": "row", "request_id",
        "request_key"}`` (one explicit canonical-L row). Nothing is reserved while it waits."""
        batch = state["batches"][batch_id]
        waiting = batch.setdefault("deferred_tail_requests", [])
        if any(r["request_id"] == request["request_id"] for r in waiting):
            raise TailRejected("duplicate_request_id", "This tail request is already waiting")
        waiting.append({**request, "deferred_at": time.time()})
        return {"batch_id": batch_id, "deferred": True, "request_id": request["request_id"],
                "waiting_for": "this batch's committed L drained and its round sealed",
                "admitted": 0, "reserved_L_gpu_h": 0.}

    @staticmethod
    def _defer_full_launch(state, batch_id, *, enabled: bool) -> None:
        """Full-launch evaluation (under ``a5x_decision_rules``): every unique final of a
        closed launch owes one canonical L. The first round keeps its tranche quota; the remaining
        unselected finals are one deferred count request, admitted by ``admit_deferred_tails`` once
        this batch's L drains, through the same tail rule and budget check as ``evaluate_more``."""
        batch = state["batches"][batch_id]
        if (not enabled or state.get("evaluation_tail_policy") == "supervisor"
                or batch.get("admission_mode") == "paired_block" or inline_evaluated(batch)
                or batch.get("stop_requested") or state.get("scientific_stop_requested")):
            return
        remaining = sum(1 for row in batch["final_rows"] if row["selection"] == "not_selected")
        request_id = f"{FULL_LAUNCH}:{batch_id}"
        if not remaining or any(r["request_id"] == request_id for r in
                                batch.get("deferred_tail_requests", []) + batch.get("deferred_tail_outcomes", [])):
            return
        TrancheLedger._defer_tail(state, batch_id, {"kind": "count", "request_id": request_id,
                                                    "requested": remaining})

    @staticmethod
    def _admit_row_tail(state, batch_id, request) -> str | None:
        """One explicit canonical-L row; None if it was admitted or claimed meanwhile."""
        batch = state["batches"][batch_id]
        if inline_evaluated(batch):
            raise TailRejected("inline_evaluated_launch", "This launch's finals are judged by Complexa's own AF2 check")
        row = next((r for r in batch["final_rows"] if r["request_key"] == request["request_key"]), None)
        if row is None:
            raise TailRejected("unknown_subject", "Deferred row is no longer a final of this batch")
        if (row["selection"] != "not_selected" or row["molecule_key"] in state["claims"]
                or keys_with(state, "obligations", _request_key, row["request_key"])):
            return None
        rid = TrancheLedger._new_round(state, batch_id, request["request_id"], 1)
        TrancheLedger._admit(state, batch, state["rounds"][rid], row)
        TrancheLedger._seal(state["rounds"][rid], "explicit_observation_request")
        return rid

    def admit_deferred_tails(self) -> dict:
        """Admit waiting tail requests whose batch is ready; one ledger mutation each.

        A request still blocked by its batch (or by a safety barrier or the budget)
        keeps waiting; one that can no longer apply (stopped batch, paired block,
        vanished row) is closed with its reason in ``deferred_tail_outcomes``."""
        state = self._read_view()
        ready = [(bid, request["request_id"]) for bid, batch in state["batches"].items()
                 for request in batch.get("deferred_tail_requests", [])
                 if (state.get("evaluation_tail_policy") == "supervisor"
                     or not self._launch_evidence(state, bid)["outstanding_canonical_L"])
                 and self._launch_evidence(state, bid)["rounds_sealed"]]
        outcomes = {}
        for bid, request_id in ready:
            def apply(state, bid=bid, request_id=request_id):
                self._require_allocation_authority(state)
                batch = state["batches"][bid]
                waiting = batch.get("deferred_tail_requests", [])
                request = next((r for r in waiting if r["request_id"] == request_id), None)
                if request is None:
                    return None
                if batch.get("stop_requested") or state.get("scientific_stop_requested"):
                    outcome = {"status": "closed", "reason": "stopped"}
                else:
                    try:
                        rid = (self._extend_tail(state, bid, request_id, request["requested"])
                               if request["kind"] == "count" else self._admit_row_tail(state, bid, request))
                    except TailRejected as exc:
                        if exc.code in {"batch_L_outstanding", "batch_round_open", "barrier_blocked"}:
                            return None  # still waiting
                        outcome = {"status": "closed", "reason": exc.code}
                    else:
                        outcome = ({"status": "already_admitted"} if rid is None else
                                   {"status": "admitted", "round_id": rid,
                                    "admitted": len(state["rounds"][rid]["admitted"])})
                batch["deferred_tail_requests"] = [r for r in waiting if r["request_id"] != request_id]
                batch.setdefault("deferred_tail_outcomes", []).append(
                    {**request, **outcome, "resolved_at": time.time()})
                return outcome
            try:
                outcome = self._mutate("deferred_tail", {"batch_id": bid, "request_id": request_id}, apply)
            except ReservationRejected:
                continue  # the budget ceiling would be exceeded now; keep waiting
            if outcome is not None:
                outcomes[request_id] = outcome
        return outcomes

    def evaluate_more(self, batch_id: str, *, request_id: str, additional_unique: int | None = None):
        # Configuration is frozen for the ledger lifetime, including across resume.
        quota = evaluation_tranche_size(self._read_view()) if additional_unique is None else _count(additional_unique)
        payload = {"batch_id": batch_id, "additional_unique": quota}
        def apply(state):
            self._require_allocation_authority(state)
            old = self._request(state, request_id, payload)
            if old is not None:
                return old["round_id"]
            try:
                rid = self._extend_tail(state, batch_id, request_id, quota)
            except TailRejected as exc:
                if exc.code == "batch_round_open":
                    raise ValueError("Extension requires this batch's own round sealed; the launch is still "
                                     "emitting finals") from exc
                if exc.code in {"barrier_blocked", "batch_L_outstanding"}:
                    raise ValueError("Extension requires this batch's committed L drained and healthy evaluation") from exc
                raise
            state["requests"][request_id] = {"payload_sha256": digest(payload), "round_id": rid}
            return rid
        return self._mutate("evaluate_more", {"request_id": request_id, **payload}, apply)

    @staticmethod
    def _backfill_choice(state, strict_receipts) -> dict | None:
        """The batch whose next unevaluated final an idle worker evaluates, or None.

        Eligible: what ``_extend_tail`` admits (healthy evaluator, no safety barrier, not a
        paired block, this batch's own L drained and its rounds sealed), not stopped (as for
        deferred tails), with an unevaluated final (not selected, molecule unclaimed) and at
        least one completed own canonical L. Nothing while an approved launch still waits
        for a worker or the campaign is stopped. Observed strict rate = strict / completed
        own canonical L, where strict is the ``canonical_evaluation_class`` of the completed L's archived receipt
        row (``strict_receipts``: local ids of receipt rows labelled strict). Highest rate;
        ties to the newest batch (approval, else reservation time)."""
        if (state.get("evaluation_tail_policy") == "supervisor" or state["evaluator_health"] != "healthy"
                or state.get("scientific_stop_requested")
                or TrancheLedger._barrier(state)["blocks_planning"]):
            return None
        if any(b["dispatch_state"] == "reserved" and not b["batch_sealed"] for b in state["batches"].values()):
            return None
        best = None
        for bid, batch in state["batches"].items():
            if batch.get("admission_mode") == "paired_block" or batch.get("stop_requested") or inline_evaluated(batch):
                continue
            if not any(r["selection"] == "not_selected" and r["molecule_key"] not in state["claims"]
                       for r in batch["final_rows"]):
                continue
            evidence = TrancheLedger._launch_evidence(state, bid)
            if evidence["outstanding_canonical_L"] or not evidence["rounds_sealed"]:
                continue
            done = [o for o in (state["obligations"].get(oid) for oid in batch["observation_ids"])
                    if o is not None and o["batch_id"] == bid and o["status"] == "complete"]
            if not done:
                continue  # no completed L: no observed rate
            strict = sum((o.get("receipt_ref") or {}).get("local_id") in strict_receipts for o in done)
            key = (strict / len(done), batch.get("approved_at", batch.get("lease_set_at", 0.)), bid)
            if best is None or key > best[0]:
                best = (key, {"batch_id": bid, "strict_L": strict, "complete_L": len(done)})
        return None if best is None else best[1]

    def idle_backfill(self, *, strict_receipts, quota: int = 1) -> dict | None:
        """Canonical L of unevaluated finals for idle workers.

        Admitted through the single tail rule (``_extend_tail``, ``quota``: the chosen batch's
        next unselected finals in emission order; one round for several idle workers,
        since an admitted round makes the batch ineligible until its L drains) under the request id ``idle_backfill:<n>``
        and event ``idle_backfill``, so reports tell it from LLM-requested tails. Reservation,
        attempts and charges are those of any canonical L. The admission prices itself
        against the ceiling, like automatic observations: a refusal is a ReservationRejected
        and never returns the unused pH reservation (``yield_to_core``). None when no
        batch is eligible."""
        event = {}  # filled by apply; _mutate logs the event after apply returns

        def apply(state):
            self._require_allocation_authority(state)
            choice = self._backfill_choice(state, strict_receipts)
            if choice is None:
                return None
            before = _budget_view(state)
            request_id = f"{IDLE_BACKFILL}:{len(state['batches'][choice['batch_id']]['round_ids'])}"
            rid = self._extend_tail(state, choice["batch_id"], request_id, max(1, int(quota)))
            try:
                _check_budget(state, before)
            except ValueError as exc:
                raise ReservationRejected(str(exc)) from exc
            event.update(choice, request_id=request_id)
            return {**choice, "kind": IDLE_BACKFILL, "request_id": request_id, "round_id": rid,
                    "obligation_ids": list(state["rounds"][rid]["admitted"])}
        return self._mutate(IDLE_BACKFILL, event, apply)

    def claim_evaluation(self, obligation_id: str, *, token: str) -> int:
        def apply(state):
            self._require_allocation_authority(state)
            obs = state["obligations"][obligation_id]
            if obs["status"] != "queued" or consumed_attempts(obs) >= MAX_ATTEMPTS or not token:
                raise ValueError("Evaluation not claimable")
            # A runtime-degraded evaluator still drains admitted L; success restores health.
            # A recorded lease overrun blocks new generation only; admitted L drains.
            if state["evaluator_health"] not in {"healthy", "degraded"}:
                raise ValueError("Evaluator unavailable")
            if _token_used(state, token):
                raise ValueError("Attempt token already used")
            obs["attempts"].append({"token": token, "status": "claimed", "charged_gpu_h": 0., "process": None})
            obs["status"] = "running"
            return len(obs["attempts"])
        return self._mutate("claim_evaluation", {"obligation_id": obligation_id, "token": token}, apply)

    def acknowledge_process(self, obligation_id: str, *, token: str, process: dict):
        # PID alone is unsafe after reuse/reboot; controller also supplies node,
        # boot ID and /proc start ticks or equivalent scheduler step identity.
        if {"pid", "start_ticks", "node", "boot_id"} - process.keys():
            raise ValueError("Incomplete worker process identity")
        def apply(state):
            obs = state["obligations"][obligation_id]
            attempt = obs["attempts"][-1]
            if attempt["token"] != token or attempt["status"] not in {"claimed", "running"}:
                raise ValueError("Process acknowledgement mismatch")
            if attempt["process"] is not None and attempt["process"] != process:
                raise ValueError("Attempt process identity changed")
            attempt.update(status="running", process=copy.deepcopy(process))
        self._mutate("acknowledge_process", {"obligation_id": obligation_id, "token": token, "process": process}, apply)

    def finish_evaluation(self, obligation_id: str, *, token: str, cumulative_gpu_h: float,
                          receipt_ref: dict | None = None, evaluation_key: str | None = None,
                          failure_reason: str | None = None, failure_class: str | None = None,
                          failure_signature: str | None = None):
        """Settle an attempt, or record a failure found before any claim.

        A *pre-claim* failure (dispatch preconditions such as a changed frozen
        input, found before ``claim_evaluation``) is recorded on a queued
        obligation as a zero-cost attempt with a fresh token: a terminal class
        makes it ``incomplete``, a transient class consumes one attempt.
        """
        value = _amount(cumulative_gpu_h)
        if (receipt_ref is None) == (failure_reason is None):
            raise ValueError("Provide either verified complete receipt or explicit failure reason")
        if receipt_ref is not None:
            RecordRef(**receipt_ref)
            require_digest(evaluation_key)
            if failure_class is not None:
                raise ValueError("A complete receipt has no failure class")
        elif not isinstance(failure_reason, str) or not failure_reason.strip():
            raise ValueError("Empty failure reason")
        else:
            failure_class = failure_class or "unclassified"
            if failure_class not in TRANSIENT_FAILURES | TERMINAL_FAILURES | ADMINISTRATIVE_FAILURES:
                raise ValueError("Unknown evaluation failure class")
        payload = {"obligation_id": obligation_id, "token": token, "cumulative_gpu_h": value,
                   "receipt_ref": receipt_ref, "evaluation_key": evaluation_key, "failure_reason": failure_reason}
        if failure_class is not None:
            payload["failure_class"] = failure_class
        if failure_signature is not None:
            payload["failure_signature"] = str(failure_signature)[:500]
        def apply(state):
            obs = state["obligations"][obligation_id]
            attempts = obs["attempts"]
            if any(a["token"] == token for a in attempts[:-1]):
                raise ValueError("Attempt token mismatch")
            if attempts and attempts[-1]["token"] == token:
                attempt = attempts[-1]
            elif (obs["status"] == "queued" and receipt_ref is None and value == 0.
                  and (not attempts or attempts[-1].get("finish_sha256")) and token
                  and not _token_used(state, token)):
                attempt = {"token": token, "status": "claimed", "charged_gpu_h": 0., "process": None,
                           "pre_claim": True}
                attempts.append(attempt)
            else:
                raise ValueError("Attempt token mismatch")
            if attempt.get("finish_sha256") is not None:
                if attempt["finish_sha256"] != digest(payload):
                    raise ValueError("Attempt completion replay changed")
                return
            if attempt["status"] not in {"claimed", "running", "held"}:
                raise ValueError("Attempt already terminal")
            if value > state["L_cap_gpu_h"] + EPS:
                _record_overrun(state, f"evaluation:{obligation_id}:{len(attempts)}", kind="evaluation",
                                subject=obligation_id, lane=obs.get("cost_lane", "core"), cap=state["L_cap_gpu_h"],
                                charged=value, reason=f"Evaluation lease overrun: {obligation_id}")
            state["spent_gpu_h"] += value
            obs["reserved_gpu_h"] = max(0., obs["reserved_gpu_h"] - _obligation_attempt_reserve(state, obs))
            attempt.update(charged_gpu_h=value, finish_sha256=digest(payload),
                           status="succeeded" if receipt_ref else "failed", failure_class=failure_class)
            if failure_signature is not None:
                attempt["failure_signature"] = payload["failure_signature"]
            if receipt_ref is not None:
                obs.update(status="complete", receipt_ref=copy.deepcopy(receipt_ref), evaluation_key=evaluation_key,
                           reserved_gpu_h=0., failure_reason=None, failure_class=None)
            elif failure_class in ADMINISTRATIVE_FAILURES:
                # Health is untouched. The retry reservation is priced on the settled state;
                # without budget the obligation closes (attempt not consumed, charge kept).
                attempt["consumes_attempt"] = False
                if _readmit_administrative_retry(state, lambda s: s["obligations"][obligation_id],
                                                 retry_gpu_h=_obligation_attempt_reserve(state, obs),
                                                 transaction="finish_evaluation"):
                    state["obligations"][obligation_id].update(
                        status="queued", failure_reason=failure_reason, failure_class=failure_class,
                        queued_at=time.time())
                else:
                    obs.update(status="incomplete", failure_reason=failure_reason, failure_class=failure_class,
                               reserved_gpu_h=0., terminal_basis=ADMINISTRATIVE_NO_BUDGET)
                return
            elif failure_class in TRANSIENT_FAILURES and consumed_attempts(obs) < MAX_ATTEMPTS:
                obs.update(status="queued", failure_reason=failure_reason, failure_class=failure_class,
                           queued_at=time.time())
            else:
                obs.update(status="incomplete", failure_reason=failure_reason, failure_class=failure_class,
                           reserved_gpu_h=0., terminal_basis=("transient_retry_exhausted"
                               if failure_class in TRANSIENT_FAILURES else "nontransient_no_retry"))
            self._observe_evaluator(state, failure_class, signature=payload.get("failure_signature"),
                                    molecule=obs["molecule_key"])
        self._mutate("finish_evaluation", payload, apply)

    @staticmethod
    def _observe_evaluator(state, failure_class, *, signature=None, molecule=None):
        """Consecutive evaluator-wide failures degrade health; a verified success restores it.

        A deterministic traceback (``input_invalid``) stays terminal for
        its input, but the same normalized signature on distinct molecules in a
        row (at least max(2, threshold)) is evaluator-wide and degrades health.
        """
        policy = state.get("evaluator_outage_policy") or {"consecutive_infrastructure_failures": 1,
                                                           "source": "default_fail_closed"}
        def degrade(streak, cause, **extra):
            if state["evaluator_health"] == "healthy":
                state["evaluator_health"] = "degraded"
                state["evaluator_degraded"] = {"since": time.time(), "streak": streak, "policy": policy,
                                               "last_failure_class": cause, **extra}
        if failure_class is None:
            state["evaluator_failure_streak"] = 0
            state["evaluator_signature_streak"] = None
            if state["evaluator_health"] == "degraded":
                state["evaluator_health"] = "healthy"
                state["evaluator_degraded"] = {**(state.get("evaluator_degraded") or {}), "recovered_at": time.time()}
            return
        if failure_class in SIGNATURE_FAILURES and signature:
            current = state.get("evaluator_signature_streak") or {}
            molecules = set(current.get("molecules", [])) if current.get("signature") == signature else set()
            molecules.add(str(molecule))
            state["evaluator_signature_streak"] = {"signature": signature, "molecules": sorted(molecules)[:64]}
            threshold = max(2, policy["consecutive_infrastructure_failures"])
            if len(molecules) >= threshold:
                degrade(len(molecules), "input_invalid_repeated_signature", signature=signature,
                        signature_threshold=threshold)
            return
        state["evaluator_signature_streak"] = None
        if failure_class not in INFRASTRUCTURE_FAILURES:
            state["evaluator_failure_streak"] = 0
            return
        streak = state.get("evaluator_failure_streak", 0) + 1
        state["evaluator_failure_streak"] = streak
        if streak >= policy["consecutive_infrastructure_failures"]:
            degrade(streak, failure_class)

    def hold_uncertain_attempt(self, obligation_id: str, *, reason: str):
        """Ambiguous process/receipt recovery must never silently launch a duplicate."""
        if not reason:
            raise ValueError("Recovery hold requires a reason")
        def apply(state):
            obs = state["obligations"][obligation_id]
            if obs["status"] != "running":
                raise ValueError("Only active attempts may enter a recovery hold")
            obs["status"] = "held"
            obs["attempts"][-1].update(status="held", recovery_reason=reason)
        self._mutate("hold_uncertain_attempt", {"obligation_id": obligation_id, "reason": reason}, apply)

    def quarantine_and_continue(self, *, request_id: str, obligation_ids: list[str], evidence_sha256: str,
                                mode: str = "operator"):
        """Controller quarantine mechanism; never an LLM action. Incomplete stays incomplete.

        Quarantine needs a healthy evaluator and settled reservations.
        In ``operator`` mode a *queued* obligation with no attempt in flight
        (e.g. one that can never be claimed) is closed as terminal
        ``incomplete`` (``failure_class=input_invalid``, zero cost, reservation
        returned) and quarantined in the same transaction, with the operator
        receipt as its reason.
        """
        require_digest(evidence_sha256)
        if mode not in {"operator", "automatic"}:
            raise ValueError("Unknown quarantine mode")
        payload = {"obligation_ids": obligation_ids, "evidence_sha256": evidence_sha256}
        def apply(state):
            if self._request(state, request_id, payload) is not None:
                return
            if state["evaluator_health"] != "healthy" or not obligation_ids:
                raise ValueError("Quarantine requires restored evaluator health and explicit failures")
            for oid in obligation_ids:
                obs = state["obligations"][oid]
                if (mode == "operator" and obs["status"] == "queued"
                        and all(a.get("finish_sha256") for a in obs["attempts"])):
                    obs.update(status="incomplete", reserved_gpu_h=0., failure_class="input_invalid",
                               failure_reason=f"operator_closed_unclaimable:{evidence_sha256}",
                               terminal_basis="operator_closed_before_claim")
                if obs["status"] != "incomplete" or obs["reserved_gpu_h"] > 1e-12 or any(
                        not a.get("finish_sha256") for a in obs["attempts"]):
                    raise ValueError("Only settled terminal incomplete obligations may be quarantined")
                obs["quarantined"] = True
                obs["quarantine"] = {"mode": mode, "request_id": request_id, "evidence_sha256": evidence_sha256,
                                     "checks": {"evaluator_health": "healthy", "remaining_reservation": "settled_zero",
                                                "campaign_budget": "checked_in_transaction"}}
            state["requests"][request_id] = {"payload_sha256": digest(payload)}
        self._mutate("quarantine_and_continue", {"request_id": request_id, "mode": mode, **payload}, apply)

    def auto_quarantine(self) -> list[str]:
        """Quarantine settled terminal incompletes after health/reservation checks."""
        state = self._read_view()
        if state["evaluator_health"] != "healthy":
            return []
        oids = sorted(oid for oid, o in state["obligations"].items()
                      if o["status"] == "incomplete" and not o["quarantined"] and o["reserved_gpu_h"] <= 1e-12
                      and all(a.get("finish_sha256") for a in o["attempts"]))
        if not oids:
            return []
        evidence = {"obligations": {oid: {k: state["obligations"][oid].get(k) for k in
                    ("failure_reason", "failure_class", "terminal_basis", "batch_id", "molecule_key")}
                    | {"attempts": len(state["obligations"][oid]["attempts"])} for oid in oids},
                    "evaluator_health": state["evaluator_health"], "ledger_revision": state["revision"]}
        self.quarantine_and_continue(request_id="auto_quarantine:" + digest(oids), obligation_ids=oids,
                                     evidence_sha256=digest(evidence), mode="automatic")
        return oids

    # ------------------------------------------------------------------
    # Accounting-only evaluator canary (restores evaluator health when no L is left)
    # ------------------------------------------------------------------

    def request_evaluator_canary(self, *, canary_input: dict, min_interval_s: float, max_per_outage: int | None,
                                 now: float | None = None) -> dict:
        """Queue one canary when the evaluator is degraded and nothing else can restore it.

        Conditions (all in one transaction): health ``degraded``; no queued /
        running / held L obligation (those drain first and their success
        restores health); no canary queued or running; an explicitly configured
        ``max_per_outage`` is an operator limit, while None uses
        the shared budget and deadline; ``min_interval_s`` since the
        last canary finished; the L-cap reservation fits the ceiling.
        Returns ``{"status": "queued"|"not_needed"|"waiting"|"exhausted", ...}``.
        """
        now = time.time() if now is None else float(now)
        _amount(min_interval_s)
        if max_per_outage is not None and (type(max_per_outage) is not int or max_per_outage < 1):
            raise ValueError("max_per_outage must be a positive integer or None")
        for key in ("path", "file_sha256", "reference_path", "reference_sha256"):
            if key not in canary_input:
                raise ValueError(f"Canary input lacks {key}")
        def apply(state):
            if state["evaluator_health"] != "degraded":
                return {"status": "not_needed", "reason": f"evaluator_health={state['evaluator_health']}"}
            active = [oid for oid, o in state["obligations"].items() if o["status"] in {"queued", "running", "held"}]
            if active:
                return {"status": "not_needed", "reason": "admitted_L_drains_first", "active_L": len(active)}
            canaries = state.setdefault("evaluator_canaries", {})
            open_ = [c for c in canaries.values() if c["status"] in {"queued", "running", "held"}]
            if open_:
                return {"status": "waiting", "reason": "canary_in_flight", "canary_id": open_[0]["canary_id"]}
            since = (state.get("evaluator_degraded") or {}).get("since", 0.)
            episode = [c for c in canaries.values() if c["created_at"] >= since]
            allowance = (None if max_per_outage is None else
                         max_per_outage + (state.get("evaluator_degraded") or {}).get("canary_allowance_extra", 0))
            if allowance is not None and len(episode) >= allowance:
                return {"status": "exhausted", "reason": f"{len(episode)} canaries failed in this outage; "
                        "operator reset-canary or evaluator requalification required", "count": len(episode)}
            last = max((c.get("finished_at") or c["created_at"] for c in episode), default=None)
            if last is not None and now - last < min_interval_s:
                return {"status": "waiting", "reason": "canary_min_interval", "next_at": last + min_interval_s}
            self._require_allocation_authority(state)
            canary_id = digest([state["archive_id"], "evaluator_canary", since, len(episode)])
            canaries[canary_id] = {"canary_id": canary_id, "status": "queued", "attempts": [],
                                   "reserved_gpu_h": state["L_cap_gpu_h"], "input": dict(canary_input),
                                   "created_at": now, "outage_since": since, "finished_at": None,
                                   "role": "evaluator_canary_accounting_only", "strict_or_SU": False}
            return {"status": "queued", "canary_id": canary_id}
        return self._mutate("evaluator_canary_request", {"time": now}, apply)

    def claim_canary(self, canary_id: str, *, token: str) -> int:
        def apply(state):
            self._require_allocation_authority(state)
            canary = state.get("evaluator_canaries", {}).get(canary_id)
            if canary is None or canary["status"] != "queued" or canary["attempts"] or not token:
                raise ValueError("Canary not claimable")
            canary["attempts"].append({"token": token, "status": "claimed", "charged_gpu_h": 0., "process": None})
            canary["status"] = "running"
            return 1
        return self._mutate("evaluator_canary_claim", {"canary_id": canary_id, "token": token}, apply)

    def acknowledge_canary_process(self, canary_id: str, *, token: str, process: dict):
        if {"pid", "start_ticks", "node", "boot_id"} - process.keys():
            raise ValueError("Incomplete worker process identity")
        def apply(state):
            attempt = state["evaluator_canaries"][canary_id]["attempts"][-1]
            if attempt["token"] != token or attempt["status"] not in {"claimed", "running"}:
                raise ValueError("Process acknowledgement mismatch")
            attempt.update(status="running", process=copy.deepcopy(process))
        self._mutate("evaluator_canary_ack", {"canary_id": canary_id, "token": token, "process": process}, apply)

    def finish_canary(self, canary_id: str, *, token: str, cumulative_gpu_h: float, verified: bool, reason: str):
        """Charge the canary (core lane); a verified receipt restores evaluator health."""
        value = _amount(cumulative_gpu_h)
        if not isinstance(verified, bool) or not reason:
            raise ValueError("Canary settlement needs a verdict and reason")
        payload = {"canary_id": canary_id, "token": token, "cumulative_gpu_h": value, "verified": verified,
                   "reason": str(reason)[:500]}
        def apply(state):
            canary = state.get("evaluator_canaries", {}).get(canary_id)
            if canary is None or not canary["attempts"] or canary["attempts"][-1]["token"] != token:
                raise ValueError("Canary attempt token mismatch")
            attempt = canary["attempts"][-1]
            if attempt.get("finish_sha256") is not None:
                if attempt["finish_sha256"] != digest(payload):
                    raise ValueError("Canary completion replay changed")
                return canary["status"]
            if value > state["L_cap_gpu_h"] + EPS:
                _record_overrun(state, f"canary:{canary_id}", kind="evaluator_canary", subject=canary_id, lane="core",
                                cap=state["L_cap_gpu_h"], charged=value, reason=f"Evaluator canary overrun: {canary_id}")
            state["spent_gpu_h"] += value
            attempt.update(charged_gpu_h=value, finish_sha256=digest(payload),
                           status="succeeded" if verified else "failed", reason=payload["reason"])
            canary.update(status="succeeded" if verified else "failed", reserved_gpu_h=0., finished_at=time.time())
            if verified and state["evaluator_health"] == "degraded":
                self._observe_evaluator(state, None)
                state["evaluator_degraded"]["recovered_by"] = {"canary_id": canary_id, "kind": "evaluator_canary"}
            return canary["status"]
        return self._mutate("evaluator_canary_finish", payload, apply)

    def reset_canary_allowance(self, *, evidence_sha256: str, request_id: str, extra: int = 1):
        """Operator receipt: allow ``extra`` further canaries in the current outage."""
        require_digest(evidence_sha256)
        if type(extra) is not int or not 1 <= extra <= 16:
            raise ValueError("extra must be an integer in 1..16")
        payload = {"evidence_sha256": evidence_sha256, "request_id": request_id, "extra": extra}
        def apply(state):
            if self._request(state, request_id, payload) is not None:
                return
            if state["evaluator_health"] != "degraded":
                raise ValueError("Canary allowance applies only to a degraded evaluator")
            degraded = state["evaluator_degraded"]
            degraded["canary_allowance_extra"] = degraded.get("canary_allowance_extra", 0) + extra
            state["requests"][request_id] = {"payload_sha256": digest(payload)}
        self._mutate("evaluator_canary_reset", payload, apply)

    @staticmethod
    def _queue_state(state, now=None):
        """Ready/running/held L. The summary is state-only; an age needs an explicit clock."""
        obligations = state["obligations"]
        ready = [dict.__getitem__(obligations, oid)
                 for oid in keys_with(state, "obligations", _obligation_tags, ("status", "queued"))]
        queued = [o["queued_at"] for o in ready if o.get("queued_at") is not None]
        out = {"ready": len(ready),
               "running": len(keys_with(state, "obligations", _obligation_tags, ("status", "running"))),
               "held": len(keys_with(state, "obligations", _obligation_tags, ("status", "held"))),
               "oldest_ready_queued_at": min(queued) if queued else None,
               "ready_without_queue_time": len(ready) - len(queued)}
        if now is not None:
            out["oldest_ready_age_s"] = now - min(queued) if queued else None
        return out

    def queue_state(self, now: float | None = None):
        return self._queue_state(self._read_view(), time.time() if now is None else float(now))

    @staticmethod
    def _barrier(state):
        """Barrier state under ``barrier_scope=launch_evaluation_obligation``.

        ``blocks_planning`` carries *safety and consistency* terms only: a common
        evaluator outage, unquarantined terminal-incomplete observations, an
        explicit blocking observation contract and a per-lease overrun under
        the ``operator_acknowledgement`` policy. (Budget exhaustion is enforced at
        commitment time by ``_check_budget``, not as a standing flag.)

        Open rounds and active (queued/running/held) obligations are *scheduling*
        state. They are reported here and summarized by ``outstanding_L``, they
        gate per-launch evidence (``_launch_evidence``) and per-batch tail
        admission, and they decide whether a drain finished (``drain_complete``),
        but they never stop campaign-wide planning: a worker becoming free is a
        planning trigger and a launch running on another worker must not block it.
        """
        open_rounds = keys_with(state, "rounds", _round_tags, "open")
        active = keys_with(state, "obligations", _obligation_tags, "active")
        incomplete = keys_with(state, "obligations", _obligation_tags, "unquarantined_incomplete")
        blocking = _blocking_observations(state)
        overruns = blocking_overruns(state)
        # A launch whose finals were all claimed by other launches owns no obligation: it
        # awaits nothing (and has no evidence of its own).
        awaiting = [bid for bid in state["batches"]
                    if (lambda e: not e["evidence_ready"] and e["evidence_status"] != ALL_CLAIMED)(
                        _evidence(state, bid))]
        return {"blocks_planning": bool(incomplete or blocking or overruns
                                         or state["evaluator_health"] != "healthy"),
                "barrier_scope": BARRIER_SCOPE,
                # Scheduling state: outstanding committed L never holds planning.
                "outstanding_L": bool(open_rounds or active),
                "launches_awaiting_evidence": sorted(awaiting),
                "open_round_ids": open_rounds, "active_obligation_ids": active, "blocking_observation_ids": blocking,
                "unquarantined_incomplete_ids": incomplete, "evaluator_health": state["evaluator_health"],
                # Keep all excess visible; only the explicit operator_acknowledgement policy blocks on it.
                "resource_violation": _violation_summary(state),
                "unacknowledged_overruns": unacknowledged_overruns(state), "blocking_overruns": overruns}

    @staticmethod
    def _launch_evidence(state, batch_id) -> dict:
        evidence = _evidence(state, batch_id)
        return {**evidence, "outstanding_obligation_ids": list(evidence["outstanding_obligation_ids"]),
                "shared_outstanding_owner_batch_ids": list(evidence["shared_outstanding_owner_batch_ids"])}

    @staticmethod
    def _launch_evidence_scan(state, batch_id) -> dict:
        """One launch's evaluation obligation and whether its rows are evidence.

        The obligation is per launch: when a generation launch finishes on a
        worker its finals are admitted up to the configured initial tranche
        (default 16). The required canonical L count is bounded by that
        quota and the launch's distinct ``molecule_key`` values: a repeated
        sequence cannot carry a second obligation. Further unselected sequences
        are not owed until an explicit tail extension admits them.

        ``evidence_ready`` means that obligation is *met*: the launch's round(s)
        are sealed, nothing it owns is still queued/running/held,
        ``admitted_canonical_evaluations >= required_canonical_evaluations``, and at least one
        observation actually completed (a launch whose every admitted L is
        terminal-incomplete has no valid evidence, however closed it is).
        ``required``/``admitted`` stay in the batch summary and in the prompt, so a
        genuine shortfall is reported instead of silently passing the gate.

        Only obligations this batch *owns* gate it. A molecule first claimed by
        another launch is attached here so this launch's row has an L result, but
        it is that other launch's obligation: it is reported under ``shared_*`` and
        never holds this launch's evidence or its tail (the obligation is per launch). It
        is also kept out of this launch's evidence counts: ``required``,
        ``admitted``, ``complete`` and ``terminal_incomplete`` cover owned
        obligations only, and ``required`` counts only the distinct finals another
        launch has not claimed (a shared molecule cannot be owed twice).

        Evidence needs at least one of the launch's OWN L completed. A launch
        whose every final was claimed by another launch owes nothing (it never blocks
        and awaits nothing) but has no evidence of its own: ``evidence_ready`` is False
        and ``evidence_status`` is ``all_claimed_by_other_launches``; the shared L stay
        the owners' evidence (``shared_*``).
        """
        batch = state["batches"][batch_id]
        # Defensive: ``_barrier`` reads this for every batch on
        # every tick. A dangling reference must not turn a barrier read into a
        # KeyError; it is counted and refuses evidence instead.
        rounds = [state["rounds"][rid] for rid in batch["round_ids"] if rid in state["rounds"]]
        obligations = [state["obligations"][oid] for oid in batch["observation_ids"] if oid in state["obligations"]]
        unresolved = ((len(batch["round_ids"]) - len(rounds))
                      + (len(batch["observation_ids"]) - len(obligations)))
        own = [o for o in obligations if o["batch_id"] == batch_id]
        shared = [o for o in obligations if o["batch_id"] != batch_id]
        outstanding = sorted(o["obligation_id"] for o in own if o["status"] in ACTIVE_OBLIGATION_STATUSES)
        shared_outstanding = [o for o in shared if o["status"] in ACTIVE_OBLIGATION_STATUSES]
        sealed = bool(rounds) and not unresolved and all(r["tranche_sealed"] for r in rounds)
        paired = batch.get("admission_mode") == "paired_block"
        admitted = len(own)
        claimed_elsewhere = {o["molecule_key"] for o in shared}
        initial_quota = evaluation_tranche_size(state)
        if batch.get("su_repeat_origin") and rounds:
            initial_quota = rounds[0]["quota"]
        required = admitted if paired else min(initial_quota, len({r["molecule_key"] for r in batch["final_rows"]}
                                                                 - claimed_elsewhere))
        # A Complexa final without a complete own AF2 check is closed but not evaluated.
        complete = sum(o["status"] == "complete" and o.get("inline_evaluation_status", "complete") == "complete"
                       for o in own)
        final_keys = {r["molecule_key"] for r in batch["final_rows"]}
        all_claimed = not paired and bool(final_keys) and not (final_keys - claimed_elsewhere)
        ready = bool(not all_claimed and sealed and not outstanding and not unresolved
                     and admitted >= required and (complete or not required))
        return {"rounds_sealed": sealed,
                "required_canonical_evaluations": required,
                "admitted_canonical_evaluations": admitted,
                "complete_canonical_L": complete,
                "terminal_incomplete_canonical_L": sum(o["status"] == "incomplete" for o in own),
                "outstanding_canonical_L": len(outstanding),
                "outstanding_obligation_ids": outstanding[:16],
                # Obligations attached to this launch's rows but owned by another launch.
                "shared_canonical_L": len(shared),
                "shared_outstanding_canonical_L": len(shared_outstanding),
                "shared_outstanding_owner_batch_ids": sorted({o["batch_id"] for o in shared_outstanding})[:8],
                "unresolved_reference_count": unresolved,
                "evidence_ready": ready,
                "evidence_status": ALL_CLAIMED if all_claimed else "ready" if ready else "not_ready"}

    def barrier(self):
        return self._barrier(self._read_view())

    @staticmethod
    def _batch_summary(state, batch_id):
        batch = state["batches"][batch_id]
        rows = batch["final_rows"]
        observations = [state["obligations"][oid] for oid in batch["observation_ids"]]
        rounds = [state["rounds"][rid] for rid in batch["round_ids"]]
        complete = all(o["status"] == "complete" for o in observations)
        sealed = all(r["tranche_sealed"] for r in rounds)
        tail_molecules = {r["molecule_key"] for r in rows if r["selection"] == "not_selected"
                          and r["molecule_key"] not in state["claims"]}
        paired = batch.get("admission_mode") == "paired_block"
        # A recorded inadmissible arm is terminal (never L); only arms with
        # neither an L final nor a recorded inadmissible endpoint are missing.
        inadmissible = sorted(batch.get("paired_inadmissible", {}))
        missing = sorted(set(batch.get("paired_design_keys", [])) - {r.get("design_key") for r in rows}
                         - set(inadmissible))
        evidence = TrancheLedger._launch_evidence(state, batch_id)
        return {"batch_sealed": batch["batch_sealed"], "tranche_sealed": sealed,
                "obligation_closed": sealed and all(o["status"] in {"complete", "incomplete"} for o in observations),
                # This launch's own evaluation obligation; rows are evidence only when ready.
                # required/admitted are promoted to the top level so the count-only views
                # (decision_context._batch_counts) carry the obligation, not just the boolean.
                "evidence_ready": evidence["evidence_ready"],
                "evidence_status": evidence["evidence_status"],
                "required_canonical_evaluations": evidence["required_canonical_evaluations"],
                "admitted_canonical_evaluations": evidence["admitted_canonical_evaluations"],
                "launch_evaluation_obligation": evidence,
                "tranche_evaluation_complete": sealed and complete,
                "pool_evaluation_complete": batch["batch_sealed"] and sealed and complete and not tail_molecules,
                "final_rows": len(rows) + len(batch.get("invalid_finals", {})),
                "eligible_final_rows": len(rows), "invalid_final_rows": len(batch.get("invalid_finals", {})),
                # The bare count cannot say WHICH rejection this batch is paying for.
                # Constant-size: one count per distinct label, never a row list.
                "invalid_final_labels": _invalid_final_labels(batch),
                "unique_sequences": len({r["molecule_key"] for r in rows}),
                "primary_selected": sum(r["selection"] == "primary_selected" for r in rows),
                # This launch's own L only; another launch's attached obligations
                # are launch_evaluation_obligation.shared_*.
                "valid_canonical_evaluation_complete": evidence["complete_canonical_L"],
                "incomplete": evidence["terminal_incomplete_canonical_L"],
                "unselected_tail": len(tail_molecules),
                "alternate_poses": sum(r["selection"] == "alternate_pose" for r in rows),
                "admission_mode": batch.get("admission_mode", "sequence_tranche"),
                **({"evaluation_source": batch["evaluation_source"],
                    "inline_evaluated": sum(r["selection"] in {"inline_evaluated", "shared_inline_evaluation"}
                                            for r in rows),
                    "inline_not_evaluated": sum(r["selection"] == "inline_not_evaluated" for r in rows)}
                   if inline_evaluated(batch) else {}),
                "dispatch_state": batch["dispatch_state"],
                **({"release": batch["release"]} if batch.get("release") else {}),
                "rounds": [{"request_id": r["request_id"], "quota": r["quota"], "admitted": len(r["admitted"]),
                            "sealed": r["tranche_sealed"], "seal_reason": r["seal_reason"]} for r in rounds],
                "paired_required_arms": len(batch.get("paired_design_keys", [])),
                "paired_missing_design_keys": missing,
                "paired_inadmissible_design_keys": inadmissible,
                "paired_canonical_evaluation_complete": bool(paired and batch["batch_sealed"] and not missing and sealed and complete)}

    def invalid_final_health(self, *, state=None):
        """Whole-archive invalid finals broken out BY FAMILY and BY LABEL.

        The per-batch ``invalid_final_rows`` (``_batch_summary``) is a bare count, so on its
        own it cannot say *which* family produces *which* kind of invalid final. A family
        whose draws are often rejected (e.g. as ``binder_is_target_copy``) can look cheap per
        design while that waste stays out of the prompt; this breakdown makes it visible.

        Shape (constant-size: a per-family count per label, never a row list):
        ``{"scope": ..., "by_family": {fam: {"invalid_finals": n, "admitted_finals": m,
        "invalid_share": f, "by_label": {label: n}}}, "totals": {...}}``.
        Denominators are stated rather than assumed, as the family summary does: the
        denominator is this family's own admitted-plus-invalid finals, so
        ``invalid_share`` reads as "of everything this family emitted".
        """
        state = self.read() if state is None else state
        by_family, totals = {}, {}
        for batch in state["batches"].values():
            family = batch.get("method_family") or "unattributed"
            entry = by_family.setdefault(family, {"invalid_finals": 0, "admitted_finals": 0,
                                                  "by_label": {}})
            entry["admitted_finals"] += len(batch.get("final_rows", []))
            for payload in (batch.get("invalid_finals") or {}).values():
                label = str((payload or {}).get("reason") or "unlabelled")
                entry["invalid_finals"] += 1
                entry["by_label"][label] = entry["by_label"].get(label, 0) + 1
                totals[label] = totals.get(label, 0) + 1
        for entry in by_family.values():
            emitted = entry["invalid_finals"] + entry["admitted_finals"]
            entry["invalid_share"] = (entry["invalid_finals"] / emitted) if emitted else None
            entry["by_label"] = dict(sorted(entry["by_label"].items()))
        return {"scope": "every archived native final of this run (whole-archive, per family)",
                "denominator": "admitted_finals + invalid_finals of the same family",
                "by_family": dict(sorted(by_family.items())),
                "totals": {"by_label": dict(sorted(totals.items())),
                           "invalid_finals": sum(totals.values()),
                           "admitted_finals": sum(e["admitted_finals"] for e in by_family.values())}}

    def summary(self, *, state=None):
        """Summarize a previously read revision, or read current state once."""
        state = self.read() if state is None else state
        value = {"profile": PROFILE, "archive_id": state["archive_id"],
                **({"evaluation_tail_policy": state["evaluation_tail_policy"]} if "evaluation_tail_policy" in state else {}),
                "evaluation_tranche_size": evaluation_tranche_size(state),
                "revision": state["revision"], "barrier": self._barrier(state),
                "spent_gpu_h": state["spent_gpu_h"], "reserved_gpu_h": _reserved(state),
                "total_gpu_h": state["total_gpu_h"],
                **({"evaluation_reservation": {
                    "mode": "measured", "attempt_reserve_gpu_h": L_attempt_reserve(state),
                    "measured_attempts": len(_measured_attempt_costs(state)),
                    "min_attempts": L_RESERVE_MIN_ATTEMPTS, "quantile": L_RESERVE_QUANTILE,
                    "attempt_cap_gpu_h": state["L_cap_gpu_h"]}} if measured_reservation(state) else {}),
                "ph_limits": state.get("ph_limits"), "ph_spent_plus_committed": _ph_usage(state),
                "ph_reservation_release": state.get("ph_reservation_release"),
                "ph_lane_unavailable": state.get("ph_lane_unavailable"),
                "evaluator": {"health": state["evaluator_health"],
                              "infrastructure_failure_streak": state.get("evaluator_failure_streak", 0),
                              "signature_streak": state.get("evaluator_signature_streak"),
                              "degraded": state.get("evaluator_degraded"),
                              "outage_policy": state.get("evaluator_outage_policy"),
                              "canaries": {cid: {k: c.get(k) for k in ("status", "created_at", "finished_at",
                                                                       "outage_since")}
                                           for cid, c in state.get("evaluator_canaries", {}).items()}},
                "lease_overrun_policy": state['lease_overrun_policy'],
                "lease_overruns": state.get("lease_overruns") or {},
                "overrun_excess": _overrun_excess(state),
                "evaluation_queue": self._queue_state(state),
                "batches": {bid: self._batch_summary(state, bid) for bid in state["batches"]}}

        from .allocation_accounting import summary as allocation_summary
        allocation = allocation_summary(state)
        if allocation is not None:
            value["allocation_accounting"] = {key: allocation[key] for key in (
                "status", "budget_gpu_h", "allocated_gpu_h", "remaining_gpu_h", "elapsed_wall_h",
                "allocated_gpu_count", "worker_gpu_count", "deadline", "provisional")}
        return value

    def materialize_pilot_budgets(self):
        for bid, batch in self._read_view()["batches"].items():
            receipt = batch.get("pilot_budget_receipt")
            if receipt:
                path = self.root / "pilot_budget_receipts" / digest(bid) / "pilot_budget_receipt.json"
                with exclusive_lock(path.with_suffix(".lock")):
                    if path.exists() and json.loads(path.read_text()) != receipt:
                        raise ValueError("Frozen paired admission budget receipt changed")
                    if not path.exists():
                        atomic_json(path, receipt)
