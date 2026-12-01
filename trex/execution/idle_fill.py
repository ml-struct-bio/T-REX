"""Controller idle fill: copy a recent productive generation setup onto a free worker.

The SU repeat (``su_repeat.try_su_repeat``) copies the setup behind the most recent confirmed
new SU once. The idle fill generalizes it for workers that would otherwise wait with nothing
queued. It uses the same trusted publication stream, the same origin checks, and the same
reservation. A setup is the approved generation candidate without its candidate ID (method,
native parameters, execution parent and intent). The source launch and every controller copy of
it (SU repeat or idle fill) share one setup.

Rules:

- Eligible: a setup behind a confirmed new SU founder whose publication snapshot is at most
  ``WINDOW_S`` old, whose source batch and copies have no stop request, and which has fewer
  controller copies (the SU repeat counts) than its allowance: ``BASE_COPIES`` plus
  ``COPIES_PER_COPY_FOUNDER`` for every confirmed new SU founder attributed to one of its
  controller copies. A setup whose copies keep finding new SU keeps its workers; one whose copies
  stop finding new SU stops after its allowance. A publication names one founder per decision,
  so the allowance undercounts copies that found several new SU at once.
- Order: fewest controller copies first (rotation), then the highest SU per generation GPU-h of
  the setup (founders attributed to the setup and its copies divided by their charged generation
  GPU-h; a setup without charged GPU-h sorts after measured ones), then the newest founder.
- Funding: the source's original generation cap, lease and review interval plus the first
  canonical AF2 evaluation, under every existing block (``su_repeat._commit_copy``).
- Record: ``su_repeat_origin`` with ``kind: idle_fill``, the origin result ID, the reason and the
  setup attribution; request ``idle_fill:<candidate ID>``; ledger event ``idle_fill``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

from ..archive import RECORD_FILES
from ..identity import digest
from ..proton.cache import signature
from ..schemas import (ActionCandidate, CANDIDATE_ID_PREFIX, EvidenceSummary, LAUNCH_ID_PREFIX,
                       LaunchDecision, ResultRecord)
from .allocation_accounting import context_authorized
from .deadline import dispatch_open
from .su_repeat import _commit_copy, _origin, _published_founder, _source_budget, _trusted
from .tranches import generation_block_reason

IDLE_FILL = "idle_fill"
#: Founders published within this much wall time make their setup eligible.
WINDOW_S = 2 * 3600.
#: Controller copies of one setup, the SU repeat included, before any copy found a new SU.
BASE_COPIES = 4
#: Further copies earned by each confirmed new SU founder attributed to a controller copy.
COPIES_PER_COPY_FOUNDER = 4


def setup_key(approved_candidate: dict) -> str:
    """The generation setup of an approved candidate: everything but its candidate ID."""
    return digest({k: v for k, v in approved_candidate.items() if k != "candidate_id"})


def copy_kind(batch) -> str | None:
    """``su_repeat`` or ``idle_fill`` for a controller copy; None for any other batch."""
    origin = batch.get("su_repeat_origin")
    return origin.get("kind", "su_repeat") if isinstance(origin, dict) else None


@dataclass(frozen=True)
class Setup:
    key: str
    anchor: str          # newest eligible founder of this setup
    tick_id: str         # its publication tick
    at: float            # its publication snapshot wall clock
    founders: int        # confirmed founders attributed to the setup and its copies
    generation_gpu_h: float
    su_per_gpu_h: float | None
    copies: int          # controller copies committed so far (SU repeat and idle fills)
    copy_founders: int = 0   # confirmed founders attributed to controller copies of the setup

    @property
    def allowance(self) -> int:
        return BASE_COPIES + COPIES_PER_COPY_FOUNDER * self.copy_founders


def _founder_batches(state) -> dict:
    """Founder result ID -> batch ID of its one complete canonical primary obligation."""
    found: dict = {}
    for obligation in state["obligations"].values():
        local = (obligation.get("receipt_ref") or {}).get("local_id")
        if local and obligation.get("status") == "complete" and obligation.get("canonical_primary"):
            found.setdefault(local, set()).add(obligation["batch_id"])
    return {anchor: next(iter(ids)) for anchor, ids in found.items() if len(ids) == 1}


def _setup_batches(state) -> dict:
    by_setup: dict = {}
    for bid, batch in state["batches"].items():
        candidate = batch.get("approved_candidate")
        if isinstance(candidate, dict):
            by_setup.setdefault(setup_key(candidate), []).append(bid)
    return by_setup


def eligible_setups(adapter, state, *, now: float) -> list[Setup]:
    """Eligible setups in fill order (module rules). Reads the publication stream and the ledger only."""
    stream = getattr(adapter, "_su_repeat_publication", None)
    if stream is None:
        return []
    founder_batch = _founder_batches(state)
    by_setup = _setup_batches(state)
    key_of = {bid: key for key, bids in by_setup.items() for bid in bids}
    founders: dict = {}
    copy_founders: dict = {}
    newest: dict = {}
    for item in stream.discoveries:
        bid = founder_batch.get(item.anchor)
        key = key_of.get(bid)
        if key is None:
            continue
        founders[key] = founders.get(key, 0) + 1
        if copy_kind(state["batches"][bid]) is not None:
            copy_founders[key] = copy_founders.get(key, 0) + 1
        if item.at is not None and 0 <= now - item.at <= WINDOW_S:
            newest[key] = item  # publication order: the last one is the newest
    setups = []
    for key, item in newest.items():
        batches = [state["batches"][bid] for bid in by_setup[key]]
        copies = sum(copy_kind(b) is not None for b in batches)
        setup = Setup(key, item.anchor, item.tick_id, item.at, founders[key], 0., None, copies,
                      copy_founders.get(key, 0))
        if copies >= setup.allowance or any(b.get("stop_requested") for b in batches):
            continue
        gpu_h = sum(float(b.get("charged_gpu_h") or 0.) for b in batches)
        setups.append(Setup(key, item.anchor, item.tick_id, item.at, founders[key], gpu_h,
                            founders[key] / gpu_h if gpu_h > 0 else None, copies, setup.copy_founders))
    return sorted(setups, key=lambda s: (s.copies, s.su_per_gpu_h is None, -(s.su_per_gpu_h or 0.), -s.at))


def try_idle_fill(adapter, evidence, *, tick_id) -> LaunchDecision | None:
    """Commit one idle fill for one free worker, or None. The caller checks that nothing is queued
    and projects the committed outbox, as for the SU repeat."""
    if not evidence or not _trusted(evidence) or evidence.target_id != adapter.target.target_id or not dispatch_open():
        return None
    archive = adapter.archive
    stamp = signature(archive.root / RECORD_FILES[EvidenceSummary])
    publication = _published_founder(adapter, evidence, stamp)
    if publication is None:
        return None
    latest, _ = publication
    state = adapter.ledger._read_view()
    paths = [archive.root / RECORD_FILES[t] for t in (ResultRecord, ActionCandidate)]
    paths.append(archive.root / "operator_interruptions.json")
    inputs = tuple(signature(path) for path in paths)
    # Eligibility only narrows with time, so an unchanged refusal is not rescanned.
    attempt = (stamp, inputs, state["revision"])
    if getattr(adapter, "_idle_fill_last_refusal", None) == attempt:
        return None
    now = time.time()
    deadline = state.get("allocation_deadline_epoch")
    if (state.get("scientific_stop_requested") or state.get("allocation_closed_at") is not None
            or generation_block_reason(state) or adapter.ledger._barrier(state)["blocks_planning"]
            or not context_authorized(state, (latest.task_context or {}).get("subject_watermark", {}).get("ledger_revision"))
            or (deadline is not None and deadline <= now)):
        adapter._idle_fill_last_refusal = attempt
        return None
    for setup in eligible_setups(adapter, state, now=now):
        try:
            resolved = _origin(adapter, state, SimpleNamespace(su_anchor_result_id=setup.anchor))
            if resolved is None:
                continue
            source, oid = resolved
            bid = source.candidate_id
            if setup_key(state["batches"][bid]["approved_candidate"]) != setup.key:
                continue
            budget = _source_budget(adapter, state, state["batches"][bid])
        except (KeyError, ValueError, TypeError, FileNotFoundError):
            continue  # Imported, legacy or contradictory source rows do not establish fill authority.
        # A deterministic ID per setup copy: a concurrent or replayed attempt cannot duplicate it.
        cid = CANDIDATE_ID_PREFIX + digest([IDLE_FILL, adapter.origin, setup.key, setup.copies])[:24]
        rate = "unmeasured" if setup.su_per_gpu_h is None else f"{setup.su_per_gpu_h:.3g}"
        reason = (f"Controller idle fill: a free worker had no queued work; copy {setup.copies + 1} of "
                  f"{setup.allowance} of generation {bid}, setup of SU founder {setup.anchor} published at "
                  f"{setup.tick_id} ({setup.founders} founder(s), {setup.copy_founders} from copies, "
                  f"{setup.generation_gpu_h:.3g} generation GPU-h, SU per GPU-h {rate}).")
        launch = LaunchDecision(f"{LAUNCH_ID_PREFIX}{tick_id}:{cid}", tick_id, cid, "selected", None, reason)
        extra = {"kind": IDLE_FILL, "origin_result_id": setup.anchor, "reason": reason,
                 "setup_sha256": setup.key, "copy_index": setup.copies,
                 "setup_founders": setup.founders, "setup_copy_founders": setup.copy_founders,
                 "setup_copy_allowance": setup.allowance, "setup_generation_gpu_h": setup.generation_gpu_h,
                 "setup_su_per_gpu_h": setup.su_per_gpu_h}

        def still_valid(current, setup=setup):
            batches = [b for b in current["batches"].values()
                       if isinstance(b.get("approved_candidate"), dict)
                       and setup_key(b["approved_candidate"]) == setup.key]
            return (sum(copy_kind(b) is not None for b in batches) == setup.copies
                    and not any(b.get("stop_requested") for b in batches))

        committed = _commit_copy(adapter, state=state, latest=latest, discovery_tick=setup.tick_id, source=source,
                                 oid=oid, budget=budget, launch=launch, request_id=f"{IDLE_FILL}:{cid}",
                                 event=IDLE_FILL, payload={"origin_result_id": setup.anchor, "reason": reason},
                                 stamp=stamp, paths=paths, inputs=inputs, origin_extra=extra,
                                 still_valid=still_valid)
        if committed is not None:
            return committed
    adapter._idle_fill_last_refusal = attempt
    return None
