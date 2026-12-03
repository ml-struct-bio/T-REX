"""Lineage and canonical-SU attribution primitives.

These functions define who receives scientific success and compute-cost credit.
They are kept independent from evidence aggregation so reducers and controllers
share one deterministic attribution contract.
"""

from __future__ import annotations
from typing import Sequence

from ..evaluation_policy import record_policy

from ..refilter_roles import (
    CANONICAL_SCORE_CONVERSION,
    PARENT_MODEL_REFOLD,
    infer_refilter_role,
)
from ..schemas import ActionCandidate, ResultRecord, TargetConstraint
from ..success_criteria import is_near_miss, is_strict_success


def _su_key(r: ResultRecord) -> str | None:
    """Official SU dedup key: strict-only Foldseek cluster id.

    No fallback is allowed for SU credit. Falling back to refilter_source or
    result_id makes raw/offline reducer replays over-count strict records as
    structurally unique successes when Foldseek bins are absent or degraded.
    Strict records without this key still contribute to strict_count/quality
    diagnostics, but not to new_su or SU/GPU-h evidence.
    """
    key = (r.bins or {}).get("foldseek_su")
    return str(key) if key else None


def _infer_refilter_role_for_record(
    r: ResultRecord,
    *,
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> str | None:
    """Role of a refilter-like ResultRecord, inferred from its lineage when no role is recorded."""
    if r.method_family != "structure_refilter":
        return None
    b = r.bins or {}
    if b.get("refilter_role"):
        return b["refilter_role"]
    ac = (spawning_actions or {}).get(r.result_id)
    if ac is not None:
        role = infer_refilter_role(ac)
        if role:
            return role
    if r.method_family == "structure_refilter":
        if any((pid or "").startswith("chain_") for pid in (r.parent_ids or [])):
            return CANONICAL_SCORE_CONVERSION
        return PARENT_MODEL_REFOLD


def resolve_generating_record(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
    _depth: int = 0,
) -> ResultRecord:
    """The RECORD that should receive primary SU/strategy credit.

    Only canonical AF2 score-conversion records are accounting plumbing: those
    walk through ``bins.refilter_source`` / ``parent_ids[1]`` / the spawning
    action's parent to credit the upstream generator or redesign. Intentional
    parent_model_refold records are adaptive refold actions, so they stay on the
    structure_refilter family/role instead of being collapsed into their parent.
    """
    if r.method_family != "structure_refilter" or _depth > 8:
        return r
    if _infer_refilter_role_for_record(
        r, spawning_actions=spawning_actions
    ) != CANONICAL_SCORE_CONVERSION:
        return r
    b = r.bins or {}
    # Try each parent reference until one resolves to a result. A file path in
    # refilter_source must not hide a valid parent_ids reference.
    ac = spawning_actions.get(r.result_id)
    sources = [
        b.get("refilter_source"),
        r.parent_ids[1] if len(r.parent_ids or []) >= 2 else None,
        ac.parent_result_id if ac is not None else None,
    ]
    parent = next(
        (by_result_id[s] for s in sources if s and s in by_result_id), None
    )
    if parent is None:
        return r  # unresolvable source → keep refilter (rare)
    return resolve_generating_record(
        parent, by_result_id=by_result_id,
        spawning_actions=spawning_actions, _depth=_depth + 1,
    )


def resolve_generating_family(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
) -> str:
    """Generating family (the method_family of resolve_generating_record)."""
    return resolve_generating_record(
        r, by_result_id=by_result_id, spawning_actions=spawning_actions,
    ).method_family


def _refilter_role_for_record(
    r: ResultRecord,
    *,
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> str | None:
    return _infer_refilter_role_for_record(r, spawning_actions=spawning_actions)


def is_canonical_su_record(
    r: ResultRecord,
    spawning_actions: dict[str, ActionCandidate] | None = None,
) -> bool:
    """Strict result eligible under its observation profile's SU policy.

    Canonical observation profiles require complete, primary canonical AF2. Under
    ``canonical_af2_structural_target_aligned`` a Complexa final judged strict by
    Complexa's own launch-pinned AF2 check (complete inline evaluation) is also
    eligible when it is its molecule's canonical primary; Foldseek deduplicates SU.
    Native AF2 measurements keep their own strict/SU interpretation.
    Parent-model refolds remain advisory under either profile.
    """
    if r.exit_status != "ok" or not is_strict_success(r.metrics, policy=record_policy(r)):
        return False
    explicit_role = (r.bins or {}).get("refilter_role")
    if explicit_role is None:
        ac = (spawning_actions or {}).get(r.result_id)
        explicit_role = infer_refilter_role(ac) if ac is not None else None
    if _canonical_observation_scope(r):
        bins = r.bins or {}
        if is_complexa_inline_record(r):
            # Judged by Complexa's own launch-pinned AF2 check; Foldseek deduplicates SU.
            return (bins.get("evaluation_status") == "complete"
                    and bins.get("canonical_evaluation_class") == "strict"
                    and bins.get("canonical_primary") == "true"
                    and structural_label_conflict(r) is None)
        return (r.method_family == "structure_refilter"
                and explicit_role != PARENT_MODEL_REFOLD
                and bins.get("observation_profile") in _CANONICAL_PROFILES
                and bins.get("evaluation_status") == "complete"
                and bins.get("canonical_evaluation_class") == "strict"
                and bins.get("canonical_primary") == "true"
                and structural_label_conflict(r) is None)
    if r.method_family == "structure_refilter":
        return explicit_role != PARENT_MODEL_REFOLD
    return True


from ..campaign_profiles import CANONICAL_OBSERVATION_PROFILES as _CANONICAL_PROFILES  # noqa: E402


def is_complexa_inline_record(r: ResultRecord) -> bool:
    """A Complexa final whose own AF2 check completed as its canonical evaluation."""
    from ..campaign_profiles import COMPLEXA_INLINE_SCORE_SOURCE, COMPLEXA_INLINE_SOURCE, complexa_inline_profile
    bins = getattr(r, "bins", None) or {}
    return (str(getattr(r, "method_family", "")).startswith("complexa_")
            and bins.get("evaluation_source") == COMPLEXA_INLINE_SOURCE
            and bins.get("strict_score_source") == COMPLEXA_INLINE_SCORE_SOURCE
            and bins.get("inline_evaluation_status") == "complete"
            and complexa_inline_profile(bins.get("observation_profile")))


def _canonical_observation_scope(r: ResultRecord) -> bool:
    """True when the campaign or the row itself is under a current canonical AF2 profile.

    An unknown configured profile fails closed (treated as canonical).
    """
    if (r.bins or {}).get("observation_profile") in _CANONICAL_PROFILES:
        return True
    from ..af2_protocol import selected_observation_profile
    try:
        return selected_observation_profile() in _CANONICAL_PROFILES
    except ValueError:
        return True

def structural_label_conflict(r: ResultRecord) -> str | None:
    """Typed conflict of a complete canonical primary L row, else None.

    ``label_value_conflict`` (completed canonical_evaluation_class disagrees with the raw metrics) or
    ``invalid_complete_metrics``. Such a row is held until resolved: it earns no SU,
    eligible SU or near-miss credit even when its numbers meet a boundary, and
    ``structural_label_conflicts`` reports it (the same predicate as the row's
    ``structural_progress`` status).
    """
    from ..structural_progress import label_conflict
    return label_conflict(r.bins, r.metrics)


def is_near_miss_credit(r: ResultRecord) -> bool:
    """A near-miss that may earn near-miss credit/pool membership: ok, near-miss metrics, no typed conflict."""
    return r.exit_status == "ok" and is_near_miss(r.metrics or {}, policy=record_policy(r)) and structural_label_conflict(r) is None


def structural_label_conflicts(results, *, limit: int = 16) -> dict:
    """Typed report of the rows ``structural_label_conflict`` holds (bounded; counts are exact)."""
    by_status: dict[str, int] = {}
    items: list[dict] = []
    total = 0
    for r in results:
        status = structural_label_conflict(r)
        if status is None:
            continue
        total += 1
        by_status[status] = by_status.get(status, 0) + 1
        items.append({"result_id": r.result_id, "status": status, "canonical_evaluation_class": (r.bins or {}).get("canonical_evaluation_class"),
                      "raw_values_class": (None if status == "invalid_complete_metrics" else
                                           "strict" if is_strict_success(r.metrics, policy=record_policy(r)) else "valid_nonstrict")})
    if not total:
        return {}
    shown = items[-max(0, int(limit)):] if limit else []
    return {"count": total, "by_status": by_status, "items": shown, "shown": len(shown), "omitted": total - len(shown),
            "rule": ("A complete canonical L whose canonical_evaluation_class conflicts with its raw metrics "
                     "(label_value_conflict) or whose metrics are invalid (invalid_complete_metrics) is held until "
                     "resolved: it earns no SU, eligible_SU or near-miss credit and is not strict or "
                     "near-miss evidence, even when its numbers meet a boundary. Newest items shown.")}


# Compatibility alias for downstream callers.
_is_canonical_su_record = is_canonical_su_record


def _strict_su_owned(results, by_result_id, spawning_actions):
    """Canonical SU records with their owner family, in SU-ownership order.

    Credit goes to the generating family through evaluation lineage. Resolved generation
    sorts before advisory refolds so ownership does not depend on archive order; the
    first record of a cluster in this order owns it.
    """
    owned = [
        (r, resolve_generating_family(
            r, by_result_id=by_result_id, spawning_actions=spawning_actions))
        for r in results
        if _is_canonical_su_record(r, spawning_actions)
    ]
    return sorted(owned, key=lambda ro: ro[1] == "structure_refilter")


def _direct_parent_record(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
) -> ResultRecord | None:
    """Resolve the concrete parent result. Prefer the spawning candidate parent over mixed
    candidate/result references in ResultRecord.parent_ids.
    """
    ac = spawning_actions.get(r.result_id)
    candidates: list[str | None] = [
        ac.parent_result_id if ac is not None else None,
    ]
    if len(r.parent_ids or []) >= 2:
        candidates.append(r.parent_ids[1])
    if r.parent_ids:
        candidates.append(r.parent_ids[0])
    for parent_id in candidates:
        if parent_id and parent_id in by_result_id:
            return by_result_id[parent_id]
    return None


def _lineage_parent_records(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
    max_depth: int = 8,
) -> list[ResultRecord]:
    """Ordered concrete ancestors needed to reproduce a parent-bound route."""
    out: list[ResultRecord] = []
    seen = {r.result_id}
    cur = _direct_parent_record(
        r, by_result_id=by_result_id, spawning_actions=spawning_actions,
    )
    depth = 0
    while cur is not None and cur.result_id not in seen and depth < max_depth:
        out.append(cur)
        seen.add(cur.result_id)
        depth += 1
        cur = _direct_parent_record(
            cur, by_result_id=by_result_id, spawning_actions=spawning_actions,
        )
    return out


def _score_conversion_parent_record(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
) -> ResultRecord | None:
    """Immediate generator/redesign record scored by a canonical AF2 conversion."""
    ac = spawning_actions.get(r.result_id)
    candidates = [ac.parent_result_id if ac is not None else None]
    bins = r.bins or {}
    candidates.extend([
        bins.get("refilter_source"),
        r.parent_ids[1] if len(r.parent_ids or []) >= 2 else None,
    ])
    for parent_id in candidates:
        if parent_id and parent_id in by_result_id:
            return by_result_id[parent_id]
    return None


def _score_conversion_lineage_records(
    r: ResultRecord,
    *,
    by_result_id: dict[str, ResultRecord],
    spawning_actions: dict[str, ActionCandidate],
) -> list[ResultRecord]:
    """Immediate scored record plus its concrete parent ancestors."""
    parent = _score_conversion_parent_record(
        r, by_result_id=by_result_id, spawning_actions=spawning_actions,
    )
    if parent is None:
        return []
    return [
        parent,
        *_lineage_parent_records(
            parent,
            by_result_id=by_result_id,
            spawning_actions=spawning_actions,
        ),
    ]


# Defined here and re-exported by trex.tick.evidence_clustering and trex.tick.archive_snapshot,
# so the final SU recomputation needs no live-tick module.
def _fallback_binder_chain_id(
    target: TargetConstraint,
    default: str = "B",
) -> str:
    target_chains = {
        str(chain).strip()
        for chain in (target.chain_ids or [])
        if str(chain).strip()
    }
    if default and default not in target_chains:
        return default
    for code in range(ord("A"), ord("Z") + 1):
        chain = chr(code)
        if chain not in target_chains:
            return chain
    return default or "B"


def index_actions_by_spawned_result(
    actions: Sequence[ActionCandidate],
    results: Sequence[ResultRecord],
) -> dict[str, ActionCandidate]:
    """Map result IDs to their immediate archived candidate parent.

    Archives without ActionCandidate records produce an empty mapping, allowing
    the reducer to use family-level recipe signatures.
    """

    action_by_candidate_id = {
        action.candidate_id: action for action in actions
    }
    spawning_action_by_result_id: dict[str, ActionCandidate] = {}
    for result in results:
        for parent_id in result.parent_ids:
            spawning_action = action_by_candidate_id.get(parent_id)
            if spawning_action is not None:
                spawning_action_by_result_id[result.result_id] = spawning_action
                break
    return spawning_action_by_result_id
