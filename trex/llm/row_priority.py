"""Evidence-first priority over the per-design input rows (structural profile).

Interleaving several selection streams and then keeping "the newest 8" would keep the
*tail* of the interleaved list, so the strict rows chosen first would be the first to
go. This module uses one deterministic order instead:

1. ``protected``  rows an open question, unfinished comparison or failure receipt
   depends on (``decision_context._protected_rows``), archive order;
2. ``admissible_parent``  registered admissible PH parents (``parent_supply.parents``
   with admission status ``admissible``), newest first -- the
   ``registered_admissible_parent`` stream of ``evidence_selection.select_examples``:
   a Proton launch must name such a parent, so it is action contract;
3. ``strict``     every canonical strict row, newest first;
4. ``near_miss``  one representative per near-miss cluster (the live near-miss (profile TM)
   pool, ``trex.tick.evidence_clustering``; an unclustered near miss is its own key,
   exactly as ``evidence_reducer.near_miss_pool_key``), the member closest to strict;
5. ``family``     per generating family (``refilter_source_family`` of an L row, else the
   row family) the canonical row closest to strict;
6. ``newest``     every remaining row, newest first.

Placement of class 2: no number of strict rows may push an admissible parent out of the
full view, so the class sits directly after the protected rows.

A row appears once, under the first class that takes it. Ties break on the stable ref
digest. "Closest to strict" compares the existing per-axis gap fields
(``structural_progress.axes[axis].gap_to_boundary``) divided by the existing near-pass
margin of that axis (``success_criteria.NEAR_PASS_MARGINS``, the normalisation
``is_near_miss`` already uses). Gaps are never summed: the descending-sorted vector of
normalised gaps is compared lexicographically (worst axis first), then the number of
unmet exclusive boundaries. This orders presentation only; it admits, ranks or
rewards nothing.

The full view shows the head of the order as full rows; the next rows travel in
``task_context.input_row_index`` -- one compact entry per row (exact ref parts, the
generating family, the class and the three exact strict metrics) -- so a row the
packer demotes is still named, with its numbers, and can be requested by ref.
"""
from __future__ import annotations

import math

from ..identity import digest
from .context_blocks import CAPS as BLOCK_CAPS

PROFILE = "priority_rows"
#: Display reasons of the six classes. ``protected`` keeps the existing reason string:
#: every protection rule in the packer keys on it.
PROTECTED = "active_question_dependency"
REASONS = {"protected": PROTECTED, "admissible_parent": "registered_admissible_parent",
           "strict": "priority_strict",
           "near_miss": "priority_near_miss_cluster_representative",
           "family": "priority_family_closest_to_strict", "newest": "priority_newest"}
CLASS_OF_REASON = {reason: cls for cls, reason in REASONS.items()}
CLASSES = tuple(REASONS)
#: Entries of ``task_context.input_row_index`` in the full view (a presentation cap; the
#: immutable ``context_indexes.input_rows`` row still lists every result): 24 one-line
#: rows.
INDEX_CAP = BLOCK_CAPS["index_rows"]
INDEX_COLUMNS = ("local_id", "row_sha256", "generating_family", "class", "pLDDT", "iPAE", "binder_scRMSD", "route_id")
CANONICAL = frozenset({"strict", "valid_nonstrict"})
STRICT_AXES = ("pLDDT", "iPAE", "binder_scRMSD")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def status(row) -> str | None:
    """Structural status of a full (``structural_progress``) or stub (``status``) row."""
    progress = row.get("structural_progress")
    if isinstance(progress, dict):
        return progress.get("status")
    return row.get("status")


def generating_family(row) -> str | None:
    """The family that generated the design: an L row belongs to its source family."""
    bins = row.get("bins") or {}
    return bins.get("refilter_source_family") or row.get("generating_family") or row.get("family")


def normalized_gaps(row) -> dict | None:
    """``gap_to_boundary / NEAR_PASS_MARGINS[axis]`` per strict axis; None if not canonical."""
    from ..success_criteria import NEAR_PASS_MARGINS
    progress = row.get("structural_progress") or {}
    if progress.get("status") not in CANONICAL:
        return None
    axes = progress.get("axes") or {}
    out = {}
    for axis, margin in NEAR_PASS_MARGINS.items():
        gap = (axes.get(axis) or {}).get("gap_to_boundary")
        if not _number(gap):
            return None
        out[axis] = gap / margin
    return out


def closeness_key(row):
    """Never summed: worst normalised axis gap first, then the next, then exclusive boundaries."""
    gaps = normalized_gaps(row)
    if gaps is None:
        return None
    axes = (row.get("structural_progress") or {}).get("axes") or {}
    unmet = sum(bool((axes.get(axis) or {}).get("exclusive_boundary_unmet")) for axis in gaps)
    return tuple(sorted(gaps.values(), reverse=True)), unmet


def near_miss_cluster(row) -> str:
    """The row's near-miss pool key (``evidence_reducer.near_miss_pool_key`` semantics)."""
    bins = row.get("bins") or {}
    return (row.get("near_miss_cluster") or bins.get("foldseek_near_miss")
            or f"near_miss_unclustered:{(row.get('ref') or {}).get('local_id')}")


def _is_near_miss(row) -> bool:
    from ..success_criteria import is_near_miss
    from ..evaluation_policy import record_policy
    return status(row) == "valid_nonstrict" and is_near_miss(row.get("metrics") or {}, policy=record_policy(row))


def priority_order(rows, dependencies, admitted=frozenset(), *, diverse=False):
    """``[(row, class, info)]`` over every internal row, in the declared class order.

    ``rows`` are the internal rows in archive order (newest last); ``dependencies`` the
    digests of the protected rows (already capped by ``CAPS["protected_input_rows"]``);
    ``admitted`` the digests of the registered admissible parents' refs.
    """
    stable = lambda r: digest(r["ref"])

    def rank(row):  # canonical rows first by closeness, then stable ref
        key = closeness_key(row)
        return (key is None, key or ((), 0), stable(row))
    taken, out = set(), []

    def take(row, cls, **info):
        key = stable(row)
        if key not in taken:
            taken.add(key)
            out.append((row, cls, info))

    for row in rows:
        if stable(row) in dependencies:
            take(row, "protected")
    # Admissible parents and strict rows newest first (archive order); the ref digest only
    # breaks ties.
    position = {stable(row): index for index, row in enumerate(rows)}
    newest = lambda r: (-position[stable(r)], stable(r))
    for row in sorted((r for r in rows if stable(r) in admitted), key=newest):
        take(row, "admissible_parent")
    for row in sorted((r for r in rows if status(r) == "strict"), key=newest):
        take(row, "strict")
    clusters = {}
    for row in rows:
        if _is_near_miss(row):
            clusters.setdefault(near_miss_cluster(row), []).append(row)
    representatives = []
    for cluster, members in clusters.items():
        best = min(members, key=rank)
        representatives.append((rank(best), cluster, len(members), best))
    for _, cluster, size, row in sorted(representatives, key=lambda item: item[:2]):
        take(row, "near_miss", near_miss_cluster=cluster, near_miss_cluster_members=size)
    families = {}
    for row in rows:
        if closeness_key(row) is not None:
            families.setdefault(generating_family(row) or "unknown", []).append(row)
    frontier = []
    for family, members in families.items():
        best = min(members, key=rank)
        frontier.append((rank(best), family, best))
    for _, family, row in sorted(frontier, key=lambda item: item[:2]):
        take(row, "family", generating_family=family)
    for row in reversed(rows):
        take(row, "newest")
    if not diverse:
        return out
    # Required rows retain precedence. Then interleave routes and recorded roots
    # within each route, preserving the incoming evidence order within a root.
    # This affects discovery cost, not execution allocation or metric thresholds.
    from collections import deque
    from ..evidence_selection import route_key
    prefix, routes = [], {}
    for item in out:
        row, cls, _ = item
        if cls in {"protected", "admissible_parent"}:
            prefix.append(item)
            continue
        bins = row.get("bins") or {}
        root = next(((key, digest(bins[key])) for key in
                     ("root_cluster_id", "structural_root_cluster_id", "root_ref", "origin_parent_key")
                     if bins.get(key) is not None), ("root_unknown", "unknown"))
        routes.setdefault(route_key(row), {}).setdefault(root, deque()).append(item)
    queues = []
    for roots in routes.values():
        queue = deque()
        while roots:
            for root in list(roots):
                queue.append(roots[root].popleft())
                if not roots[root]:
                    del roots[root]
        queues.append(queue)
    while any(queues):
        for queue in queues:
            if queue:
                prefix.append(queue.popleft())
    return prefix


def availability(rows, dependencies, admitted=frozenset()) -> dict:
    """What each class could show at most (the denominators of the coverage receipt)."""
    clusters = {near_miss_cluster(r) for r in rows if _is_near_miss(r)}
    families = {generating_family(r) or "unknown" for r in rows if closeness_key(r) is not None}
    return {"protected": sum(digest(r["ref"]) in dependencies for r in rows),
            "admissible_parent": sum(digest(r["ref"]) in admitted for r in rows),
            "strict": sum(status(r) == "strict" for r in rows),
            "near_miss_rows": sum(_is_near_miss(r) for r in rows),
            "near_miss_clusters": len(clusters),
            "near_miss_clustered": any(not c.startswith("near_miss_unclustered:") for c in clusters),
            "families_with_canonical_rows": len(families), "rows": len(rows)}


def index_entry(row, cls) -> list:
    """Compact, exact entry: ref parts, generating family, class and the canonical strict metrics.

    The metrics are the canonical L values only; a row without a complete canonical L
    carries ``null`` (its native metrics are a different protocol and stay in the row).
    """
    ref = row.get("ref") or {}
    metrics = row.get("metrics") or {}
    canonical = status(row) in CANONICAL
    return [ref.get("local_id"), ref.get("row_sha256"), generating_family(row), cls,
            *[(metrics.get(axis) if canonical else None) for axis in STRICT_AXES], row.get("route_id")]


def index_legend(archive_id) -> dict:
    """Constant per archive: how to read an entry and turn it into a lookup ref."""
    from ..decision_context import LIMITS
    return {"columns": list(INDEX_COLUMNS), "archive_id": archive_id, "kind": "result",
            "metrics": "exact canonical L values; null = the row has no complete canonical L",
            "route_id": "exact requested generator setup in evidence.route_ledger; null = no generator-route link; consult the full row for role and provenance; omitted routes can be looked up by route_id",
            "order": "priority: " + ", ".join(CLASSES) + "; entries are rows not sent in full",
            "lookup": (f"To read up to {LIMITS['max_refs_per_lookup']} entries in full, reply with ONLY "
                       "{\"snapshot_id\": <task_context.snapshot_id>, \"needs_context_refs\": [{\"archive_id\": "
                       "<archive_id>, \"kind\": \"result\", \"local_id\": <local_id>, \"row_sha256\": "
                       "<row_sha256>}], \"rationale\": \"...\"} -- no other key; a decision carrying "
                       "needs_context_refs is refused as malformed.")}


def selection_receipt(rows, dependencies, chosen, *, admitted=frozenset(), full_row_cap=None, diverse=False) -> dict:
    """Selection-stage receipt (``input_row_coverage.selection_receipt``)."""
    from ..evidence_selection import route_key
    routes, shown = {route_key(r) for r in rows}, {route_key(r) for r in chosen}
    return {"profile": "priority_routes_and_roots" if diverse else PROFILE,
            "available": availability(rows, dependencies, admitted),
            "full_row_cap": full_row_cap,
            "route_coverage": {"known_total": len(routes), "shown": len(shown), "omitted": len(routes - shown)},
            "order": (["protected", "admissible_parent", "interleaved_routes_and_recorded_roots"]
                      if diverse else list(CLASSES)),
            "closeness": ("per strict axis gap_to_boundary / NEAR_PASS_MARGINS[axis]; descending-sorted vector "
                          "compared lexicographically (worst axis first), never summed; ties by stable ref"),
            "quality_scalar": None, "native_canonical_numeric_ranking": False}


def annotate(shown, info) -> dict:
    """A near-miss representative names its near-miss pool cluster and how many near misses it stands for."""
    if info.get("near_miss_cluster"):
        shown["near_miss_cluster"] = {"id": info["near_miss_cluster"], "members": info["near_miss_cluster_members"]}
    return shown


def index_view(archive_id, rest, *, diverse=False) -> dict:
    """``task_context.input_row_index``: the next rows of the order as exact compact entries."""
    entries = [index_entry(row, cls) for row, cls, _ in rest[:INDEX_CAP]]
    legend = index_legend(archive_id)
    if diverse:
        legend["order"] = "protected, admissible parents, interleaved routes/recorded roots; within each root existing evidence priority"
    return {"profile": "priority_routes_and_roots" if diverse else PROFILE, "legend": legend, "rows": entries,
            "not_listed": len(rest) - len(entries),
            "not_listed_route": ("rows neither in input_rows nor here: page "
                                 "task_context.presentation.context_indexes.input_rows (field items)")}


def coverage(receipt, full_rows, index) -> dict:
    """``input_row_coverage.priority``: per class, what was available and what was transmitted."""
    rows = (index or {}).get("rows") or []
    return {"profile": PROFILE, "available": (receipt or {}).get("available"),
            "transmitted": class_counts(full_rows, rows), "index_entries": len(rows),
            "not_listed": (index or {}).get("not_listed")}


def class_of(row) -> str | None:
    """The priority class a transmitted row or index entry was selected under."""
    if isinstance(row, list):
        return row[3] if len(row) > 3 else None
    return CLASS_OF_REASON.get(row.get("display_reason"))


def class_counts(full_rows, index_rows) -> dict:
    """Per class: rows transmitted in full and rows transmitted as index entries."""
    out = {cls: {"full": 0, "indexed": 0} for cls in CLASSES}
    for row in full_rows or []:
        cls = class_of(row)
        if cls in out:
            out[cls]["full"] += 1
    for entry in index_rows or []:
        cls = class_of(entry)
        if cls in out:
            out[cls]["indexed"] += 1
    return out
