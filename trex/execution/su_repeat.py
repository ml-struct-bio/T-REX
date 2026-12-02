"""Controller-authorized generation repeat following a published canonical SU discovery."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from ..archive import RECORD_FILES
from ..campaign_contract import native_parameters
from ..campaign_profiles import COMPLEXA_INLINE_SOURCE
from ..evidence.attribution import is_canonical_su_record, is_complexa_inline_record
from ..identity import RecordRef, digest
from ..proton.cache import signature
from ..schemas import (ActionCandidate, CANDIDATE_ID_PREFIX, EvidenceSummary, LAUNCH_ID_PREFIX,
                       LaunchDecision, ResultRecord, to_jsonable)
from . import campaign_runtime
from .allocation_accounting import context_authorized
from .deadline import dispatch_open
from .tranches import ReservationRejected, _amount, generation_block_reason


def _trusted(row):
    return (row.su_basis == "trusted" and row.foldseek_su_status == "ok"
            and row.foldseek_su_coverage == 1 and row.structure_dedup_fallback_count == 0
            and row.run_su_count > 0 and bool(row.su_anchor_result_id))


@dataclass(frozen=True)
class Discovery:
    """One confirmed new SU founder in publication order; ``at`` is its snapshot's wall clock."""
    anchor: str
    tick_id: str
    at: float | None


@dataclass
class _Publications:
    latest: EvidenceSummary | None = None
    discovery: EvidenceSummary | None = None
    high_water: int = 0
    founders: set[str] = field(default_factory=set)
    stamp: tuple | None = None
    discoveries: list[Discovery] = field(default_factory=list)


def record_su_publication(adapter, evidence):
    """Observe a published evidence row, in archive order. Startup replays this same stream."""
    if evidence.target_id != adapter.target.target_id:
        return
    stream = getattr(adapter, "_su_repeat_publication", None)
    if stream is None:
        stream = adapter._su_repeat_publication = _Publications()
    anchor = evidence.su_anchor_result_id
    if (anchor and anchor not in stream.founders and _trusted(evidence)
            and evidence.run_su_hwm == evidence.run_su_count and evidence.run_su_count > stream.high_water
            and evidence.run_su_hwm_delta == evidence.run_su_count - stream.high_water):
        stream.discovery = evidence
        at = (evidence.task_context or {}).get("current_time_unix")
        stream.discoveries.append(Discovery(anchor, evidence.tick_id,
                                            float(at) if type(at) in (int, float) else None))
    if anchor:
        stream.founders.add(anchor)
    stream.high_water = max(stream.high_water, evidence.run_su_count, evidence.run_su_hwm or 0)
    stream.latest = evidence
    stream.stamp = signature(adapter.archive.root / RECORD_FILES[EvidenceSummary])
    # Clustering may elect a different founder as clusters merge. Only a new
    # confirmed gain supersedes the source of a historical discovery.
    return stream.discovery.su_anchor_result_id if _trusted(evidence) and stream.discovery else None


def _published_founder(adapter, evidence, stamp):
    stream = getattr(adapter, "_su_repeat_publication", None)
    if stream is None:
        for row in adapter.archive.iter_records(EvidenceSummary, copy_records=False):
            record_su_publication(adapter, row)
        stream = getattr(adapter, "_su_repeat_publication", None)
    if (stream is None or stream.stamp != stamp or stream.discovery is None
            or not _trusted(stream.latest) or stream.latest.tick_id != evidence.tick_id
            or stream.latest.su_anchor_result_id != evidence.su_anchor_result_id):
        return None
    return stream.latest, stream.discovery


def _only(items):
    values = list(items)
    if len(values) != 1:
        raise ValueError("Missing or ambiguous generation provenance")
    return values[0]


def _referenced_rows(adapter, cls, id_field, ids):
    """Keep just this discovery's archive joins across unrelated ledger mutations."""
    root = adapter.archive.root
    key = (tuple(ids), signature(root / RECORD_FILES[cls]),
           signature(root / "operator_interruptions.json") if cls is ResultRecord else None)
    cache = getattr(adapter, "_su_repeat_rows", None)
    if cache is None:
        cache = adapter._su_repeat_rows = {}
    if cls not in cache or cache[cls][0] != key:
        wanted = set(ids)
        cache[cls] = (key, [r for r in adapter.archive.iter_records(cls, copy_records=False)
                            if getattr(r, id_field) in wanted])
    return cache[cls][1]


def _origin(adapter, state, latest):
    """Resolve both the exact settled receipt and the source row/candidate it scores."""
    anchor = latest.su_anchor_result_id
    obligation = _only(o for o in state["obligations"].values()
                       if (o.get("receipt_ref") or {}).get("local_id") == anchor)
    oid = obligation["obligation_id"]
    bid = obligation["batch_id"]
    batch = state["batches"][bid]
    if (obligation["status"] != "complete" or not obligation["canonical_primary"]
            or state["claims"].get(obligation["molecule_key"]) != oid
            or batch.get("admission_mode") == "paired_block" or batch.get("native_resource") == "cpu"
            or batch.get("stop_requested") or not batch.get("dispatch_token")):
        return None
    final = _only(r for r in batch["final_rows"] if r.get("obligation_id") == oid
                  and r["source_ref"] == obligation["source_ref"])
    inline = obligation.get("evaluation_source") == COMPLEXA_INLINE_SOURCE
    if (final["selection"] != ("inline_evaluated" if inline else "primary_selected")
            or final["request_key"] != obligation["request_key"]
            or final["molecule_key"] != obligation["molecule_key"]):
        return None
    if inline:
        return _inline_origin(adapter, obligation, batch)

    refs = [RecordRef(**obligation[key]) for key in ("receipt_ref", "source_ref")]
    if any(ref.archive_id != adapter.origin or ref.kind != "result" for ref in refs):
        return None
    rows = _referenced_rows(adapter, ResultRecord, "result_id", [r.local_id for r in refs])
    observed, native = [_only(r for r in rows if r.result_id == ref.local_id) for ref in refs]
    if any(digest(to_jsonable(row)) != ref.row_sha256 or row.target_id != adapter.target.target_id
           for row, ref in zip((observed, native), refs)):
        return None
    if native.bins.get("archive_id", adapter.origin) != adapter.origin:
        return None
    bins = observed.bins
    if (observed.method_family != "structure_refilter" or not is_canonical_su_record(observed)
            or bins.get("archive_id") != adapter.origin
            or bins.get("observation_profile") != adapter.observation_profile
            or bins.get("canonical_evaluation_class") != "strict" or bins.get("canonical_primary") != "true"
            or bins.get("evaluation_status") != "complete" or bins.get("refilter_role") != "canonical_score_conversion"
            or bins.get("tranche_obligation_id") != oid or bins.get("evaluation_key") != obligation["evaluation_key"]
            or bins.get("molecule_key") != obligation["molecule_key"] or bins.get("refilter_source") != native.result_id
            or len(observed.parent_ids) != 2 or observed.parent_ids[1] != native.result_id):
        return None

    eval_id = observed.parent_ids[0]
    candidates = _referenced_rows(adapter, ActionCandidate, "candidate_id", [bid, eval_id])
    evaluation, generator = [_only(c for c in candidates if c.candidate_id == cid) for cid in (eval_id, bid)]
    params = evaluation.config_delta
    if (evaluation.method_family != observed.method_family or evaluation.refilter_role != "canonical_score_conversion"
            or evaluation.parent_result_id != native.result_id or params.get("source_ref") != obligation["source_ref"]
            or params.get("tranche_obligation_id") != oid or params.get("request_key") != obligation["request_key"]):
        return None
    return _generator_origin(adapter, batch, generator, native, oid)


def _inline_origin(adapter, obligation, batch):
    """The anchor is the Complexa final itself, judged by Complexa's own AF2 check."""
    oid, bid = obligation["obligation_id"], obligation["batch_id"]
    ref = RecordRef(**obligation["source_ref"])
    if (obligation["receipt_ref"] != obligation["source_ref"] or ref.archive_id != adapter.origin
            or ref.kind != "result"):
        return None
    native = _only(r for r in _referenced_rows(adapter, ResultRecord, "result_id", [ref.local_id])
                   if r.result_id == ref.local_id)
    bins = native.bins
    if (digest(to_jsonable(native)) != ref.row_sha256 or native.target_id != adapter.target.target_id
            or not is_complexa_inline_record(native) or not is_canonical_su_record(native)
            or bins.get("archive_id") != adapter.origin
            or bins.get("observation_profile") != adapter.observation_profile
            or bins.get("canonical_evaluation_class") != "strict" or bins.get("evaluation_status") != "complete"
            or bins.get("molecule_key") != obligation["molecule_key"]):
        return None
    generator = _only(c for c in _referenced_rows(adapter, ActionCandidate, "candidate_id", [bid])
                      if c.candidate_id == bid)
    return _generator_origin(adapter, batch, generator, native, oid)


def _generator_origin(adapter, batch, generator, native, oid):
    """The approved generation launch that produced ``native``, still executable as approved."""
    bid = batch["candidate_id"]
    if (native.exit_status != "ok" or generator.method_family == "structure_refilter"
            or generator.method_family != native.method_family or batch["method_family"] != native.method_family
            or native.parent_ids != [bid] + ([generator.parent_result_id] if generator.parent_result_id else [])
            or batch.get("approved_candidate") != to_jsonable(generator)
            or (batch.get("approved_launch") or {}).get("candidate_id") != bid
            or not (batch.get("approved_launch") or {}).get("launch_id")
            or "execution_parent_ref" not in generator.intent_contract
            or not isinstance(generator.config_delta, dict)):
        return None
    cap = campaign_runtime.capabilities(adapter).get(generator.method_family)
    if (not cap or not cap["executable"] or cap.get("native_setup", {}).get("native_resource") == "cpu"
            or cap["requires_parent_pdb"] != bool(generator.parent_result_id)):
        return None
    native_parameters(cap, generator.config_delta, generator.method_family)
    campaign_runtime.validate_parent(adapter, generator)
    return generator, oid


def _source_budget(adapter, state, batch):
    """Original approved native GPU cap, wall duration, and review, independent of later extensions."""
    if prior := batch.get("su_repeat_origin"):
        return tuple(_amount(prior[k], positive=True) for k in ("native_gpu_h", "lease_duration_s", "next_review_after_s"))
    action = batch["approval_action"]
    cid = batch["candidate_id"]
    decision = state["scientific_decisions"][batch["wave_request_id"]]
    approved = ((action["action"] == "continue" and action in decision["actions"])
                or (action["action"] == "ranked_start" and action == decision.get("system_action")))
    if (not approved or action["subject_ref"] != {
            "archive_id": adapter.origin, "kind": "candidate", "local_id": cid}
            or cid not in decision["approved_candidate_ids"]):
        raise ValueError("Generation approval missing")
    inc = action["resource_increment"]
    response = decision["responses"][action["request_id"]]
    if response.get("batch_id") != cid or response.get("approved") is not True:
        raise ValueError("Generation reservation missing")
    # Queued extensions can move lease_set_at later. The exact decision snapshot retains
    # the original reference clock for that case; never lengthen the original lease.
    clock = batch["lease_set_at"]
    if batch.get("lease_revision", 1) > 1:
        clocks = [row.task_context.get("current_time_unix") for row in
                  adapter.archive.iter_records(EvidenceSummary, copy_records=False)
                  if (row.task_context or {}).get("snapshot_id") == action["snapshot_id"]]
        if clocks:
            clock = min(clocks)
    # A copy is made only after its setup found an SU, so a source whose first lease the controller
    # shortened (first_lease) is copied at the GPU-h the Supervisor approved, not at the shortened cap.
    approved_gpu_h = (batch.get("first_lease_clamp") or {}).get("requested_gpu_h")
    native = approved_gpu_h if approved_gpu_h is not None else min(response["native_gpu_h"], batch["cap_gpu_h"])
    return (_amount(native, positive=True),
            _amount(inc["lease_expires_at"] - clock, positive=True),
            _amount(inc["next_review_after_s"], positive=True))


def try_su_repeat(adapter, evidence, *, tick_id) -> LaunchDecision | None:
    """Commit once per published founder. The caller projects this candidate's committed outbox."""
    if not evidence or not _trusted(evidence) or evidence.target_id != adapter.target.target_id or not dispatch_open():
        return None
    archive = adapter.archive
    evidence_path = archive.root / RECORD_FILES[EvidenceSummary]
    stamp = signature(evidence_path)
    publication = _published_founder(adapter, evidence, stamp)
    if publication is None:
        return None
    latest, discovery = publication
    anchor = discovery.su_anchor_result_id
    cid = CANDIDATE_ID_PREFIX + digest(["su_repeat", adapter.origin, anchor])[:24]
    state = adapter.ledger._read_view()
    if cid in state["batches"] or state.get("scientific_stop_requested"):
        return None
    # Eligibility is re-examined after an archive append or ledger change; unchanged idle polls
    # do not scan history, resolve a parent, or acquire an exclusive transaction.
    paths = [archive.root / RECORD_FILES[t] for t in (ResultRecord, ActionCandidate)]
    paths.append(archive.root / "operator_interruptions.json")
    inputs = tuple(signature(path) for path in paths)
    attempt = (stamp, inputs, state["revision"], anchor)
    if getattr(adapter, "_su_repeat_last_refusal", None) == attempt:
        return None
    try:
        resolved = _origin(adapter, state, discovery)
        if resolved is None:
            adapter._su_repeat_last_refusal = attempt
            return None
        source, oid = resolved
        bid = source.candidate_id
        native_cap, duration, review = _source_budget(adapter, state, state["batches"][bid])
    except (KeyError, ValueError, TypeError, FileNotFoundError):
        # Imported, legacy or contradictory source rows do not establish repeat authority.
        adapter._su_repeat_last_refusal = attempt
        return None

    launch = LaunchDecision(f"{LAUNCH_ID_PREFIX}{tick_id}:{cid}", tick_id, cid, "selected", None,
                            f"Controller SU repeat of generation {bid} after canonical discovery {anchor}.")
    committed = _commit_copy(adapter, state=state, latest=latest, discovery_tick=discovery.tick_id, source=source,
                             oid=oid, budget=(native_cap, duration, review), launch=launch,
                             request_id=f"su_repeat:{cid}", event="su_repeat",
                             payload={"origin_result_id": anchor}, stamp=stamp, paths=paths, inputs=inputs)
    if committed is None:
        adapter._su_repeat_last_refusal = attempt
    return committed


def _commit_copy(adapter, *, state, latest, discovery_tick, source, oid, budget, launch, request_id, event,
                 payload, stamp, paths, inputs, origin_extra=None, still_valid=None):
    """Reserve one controller copy of ``source`` (fresh candidate ID ``launch.candidate_id``) at the
    source's original generation cap, lease and review plus the first canonical evaluation.

    The SU repeat and the idle fill share this transaction; every existing block is rechecked under
    the ledger lock. ``origin_extra`` adds the idle fill's kind, reason and setup attribution to the
    recorded origin; ``still_valid`` rechecks the fill's own conditions on the locked state."""
    archive = adapter.archive
    evidence_path = archive.root / RECORD_FILES[EvidenceSummary]
    cid = launch.candidate_id
    bid = source.candidate_id
    native_cap, duration, review = budget
    candidate = replace(source, candidate_id=cid)
    grant_action = (origin_extra or {}).get("kind", "su_repeat")

    def reserve(current):
        now = time.time()
        deadline = current.get("allocation_deadline_epoch")
        if (cid in current["batches"] or current["archive_id"] != adapter.origin
                or current.get("allocation_closed_at") is not None or not dispatch_open()
                or current.get("scientific_stop_requested") or generation_block_reason(current)
                or adapter.ledger._barrier(current)["blocks_planning"]
                or current["batches"][bid].get("stop_requested")
                or not context_authorized(current, (latest.task_context or {}).get("subject_watermark", {}).get("ledger_revision"))
                or signature(evidence_path) != stamp or tuple(signature(p) for p in paths) != inputs
                or current["obligations"][oid] != state["obligations"][oid]
                or current["batches"][bid].get("approved_candidate") != to_jsonable(source)
                or (deadline is not None and deadline - now < (native_cap + current["L_cap_gpu_h"]) * 3600)
                or (still_valid is not None and not still_valid(current))):
            return None
        try:
            adapter.ledger._require_allocation_authority(current)
        except ValueError:  # A concurrent pause or controller rollover.
            return None
        source_batch = current["batches"][bid]
        if source_batch.get("lease_revision") != state["batches"][bid].get("lease_revision"):
            return None
        wall = min(duration, native_cap * 3600)
        cadence = min(review, wall / 2)
        quota = (current["rounds"][source_batch["round_ids"][0]]["quota"]
                 if current.get("evaluation_tail_policy") == "supervisor" else 1)
        origin = {"evidence_tick": discovery_tick, "latest_evidence_tick": latest.tick_id,
                  "receipt_ref": current["obligations"][oid]["receipt_ref"], "obligation_id": oid,
                  "source_ref": current["obligations"][oid]["source_ref"], "source_candidate_id": bid,
                  "source_launch_id": source_batch["approved_launch"]["launch_id"], "native_gpu_h": native_cap,
                  "lease_duration_s": wall, "next_review_after_s": cadence, "initial_quota": quota,
                  **(origin_extra or {})}
        inline = source_batch.get("evaluation_source")
        batch = adapter.ledger._reserve_member(current, {"candidate_id": cid, "native_cap_gpu_h": native_cap,
            "lease_expires_at": now + wall, **({"evaluation_source": inline} if inline else {})},
            request_id=request_id, family=source.method_family, initial_quota=quota)
        batch.update(approved_candidate=to_jsonable(candidate), approved_launch=to_jsonable(launch),
                     su_repeat_origin=origin, approved_at=now, last_review_at=now,
                     next_review_after_s=cadence, lease_revision=1)
        # Commit a real first evaluation even in measured mode before any cost samples exist.
        first = current["rounds"][batch["round_ids"][0]]
        # An inline-evaluated copy (Complexa's own AF2 check) launches no L and reserves none.
        first["attempt_reserve_gpu_h"] = 0. if inline else current["L_cap_gpu_h"]
        grant = {"action": grant_action, "origin": origin, "request_id": request_id}
        current.setdefault("scientific_decisions", {})[request_id] = {
            "approved_candidate_ids": [cid], "actions": [], "system_action": grant,
            "snapshot_id": (latest.task_context or {}).get("snapshot_id"), "payload_sha256": digest(grant),
            "responses": {request_id: {"batch_id": cid, "approved": True, "initial_quota": quota,
                                      "native_gpu_h": native_cap, "lease_expires_at": batch["lease_expires_at"]}}}
        return launch

    try:
        return adapter.ledger._mutate(event, {"request_id": request_id, **payload}, reserve)
    except ReservationRejected:
        return None
