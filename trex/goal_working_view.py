"""Representative detail in the goal view; raw history remains snapshot-addressable.

No new success/failure classification or scientific veto. Select from the existing
working rows, preserving protected/admissible rows. Exact aggregates are untouched.
Rows not selected retain their positions, measured values, execution history and
evaluation scope as short rows. Other detail remains snapshot-addressable;
validation must not reconstruct hidden geometry/provenance as transmitted evidence.
"""
from .context_profiles import uses_goal_context
from .identity import digest
from .evidence_selection import route_key
from .llm.row_priority import PROTECTED, status, closeness_key

PROFILE = "goal_representative_details"


def select(body):
    context = body.get("task_context") or {}
    if not uses_goal_context(context):
        return None
    rows, index = context.get("input_rows"), context.get("input_row_index")
    if (not isinstance(rows, list) or not isinstance(index, dict)
            or not isinstance(index.get("rows"), list)):
        return None
    from .decision_dependencies import _refs, _facts
    from .decision_context import row_stub
    # Existing candidate baselines/parents are known before this role's decision.
    # Do not hide them and then pay for a dependency repair to get them back.
    required = set()
    for candidate in body.get("candidates") or []:
        if isinstance(candidate, dict):
            required.update(digest(ref) for ref in _refs(candidate.get("intent_contract")))
    kept, groups = set(), {}
    for i, row in enumerate(rows):
        if (row.get("display_reason") in {PROTECTED, "registered_admissible_parent"}
                or digest(row.get("ref")) in required):
            kept.add(i)
            continue
        bins = row.get("bins") or {}
        state = status(row)
        progress = row.get("structural_progress") or {}
        # Captured or already packed views may contain a shared-axis path rather
        # than inline gaps. Do not treat that string as measurements or silently
        # pick a favorable representative without the actual comparable axes.
        if (state in {"strict", "valid_nonstrict"}
                and (not isinstance(progress, dict)
                     or not isinstance(progress.get("axes"), dict)
                     or any(not isinstance(v, dict) for v in progress["axes"].values()))):
            kept.add(i)
            continue
        # Unknown cluster is never merged with another unknown structure.
        cluster = (bins.get("foldseek_su") or digest(row.get("ref"))) if state == "strict" else None
        # Preserve distinctions already recorded by the evaluator/controller.
        key = (route_key(row), state, bins.get("evaluation_status"),
               bins.get("failure_category"), cluster)
        groups.setdefault(key, []).append(i)
    for members in groups.values():
        ranked = [(closeness_key(rows[i]), i) for i in members]
        if all(key is not None for key, _ in ranked) and status(rows[members[0]]) == "valid_nonstrict":
            # Keep both ends of the observed deficit range: a favorable example
            # must not erase an unfavorable completed measurement.
            kept.add(min(ranked)[1])
            kept.add(max(ranked)[1])
        else:
            kept.add(members[0])  # existing route/root priority, not invented recency
    removed = [row for i, row in enumerate(rows) if i not in kept]
    if not removed:
        return None
    reduced = []
    for i, row in enumerate(rows):
        if i in kept:
            reduced.append(row)
        else:
            stub = row_stub(row)
            # Scope remains in bins/common_bins. The emergency stub's lifted
            # defaults would otherwise turn absent scope into explicit null and
            # overwrite shared scope when the dependency consumer reads it.
            stub.pop("canonical_evaluation_class", None)
            stub.pop("observation_profile", None)
            # Explicitly transmit scope, including protocol/status, and retain
            # execution_history through the existing stub. Never restore hidden
            # geometry/provenance behind the model's back.
            stub["bins"] = _facts(row)["scope"]
            reduced.append(stub)
    context["input_rows"] = reduced
    coverage = context.get("input_row_coverage")
    if isinstance(coverage, dict):
        coverage.update(shown=len(rows), detailed=len(kept), packed=True)
    receipt = {"profile": PROFILE, "previously_shown": len(rows), "shown": len(rows), "detailed": len(kept),
               "demoted_to_stubs": len(removed),
               "scope": "existing working rows, not a new whole-archive selection",
               "meaning": "Protected/admissible rows, recorded strict clusters, route/status examples and "
               "both ends of completed deficit ranges remain detailed. Other rows retain their positions, exact "
               "metrics/refs, execution history and evaluator scope. Other detail is retrievable, not shown; whole-history summaries unchanged. "
               "This is presentation, not a route ranking, stagnation verdict or method restriction."}
    context["goal_detail_selection"] = receipt
    return receipt
