"""Bounded presentation of the frozen decision state, never an admission policy.

The archive/snapshot and validator retain the full records. Truncation is explicit;
an omitted record is neither a failed design nor permission to execute a method.

Every collection has a hard presentation cap. Protected (active)
items may exceed the 16-row history cap but never these caps; every
omitted member is listed in ``task_context.context_indexes`` (immutable,
hash-bound snapshot rows). Numbers are never
rounded or truncated; only free-text narrative is bounded, with an explicit marker.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import is_dataclass
from .campaign_profiles import modern_reasoning, STRUCTURAL_GOAL_PROFILE
from .evaluation_policy import from_document

import copy

from .identity import digest
from .llm.context_blocks import CAPS as BLOCK_CAPS
from .schemas import to_jsonable
from .evidence.counts import strict_per_su

PROFILE = "compact_decision_context"
# target-frame value of the ``legacy`` / ``tm06_only_v1`` profiles, kept for importers; the threshold shown per run is the
# active profile's (trex.diversity_profile.su_tm_threshold).
TM06_THRESHOLD = 0.6
LIMITS = {"input_rows": 16, "detail_refs": 128, "collection_rows": 16}
# Hard presentation caps; omitted members are counted.
CAPS = {"protected_input_rows": 32, "episodes": 24, "episode_refs": 2, "questions": 16,
        "question_dependencies": 2, "paired_groups_protected": 4, "paired_groups_recent": 4, "arm_mutations": 8,
        "batches_protected": 16, "batches_recent": 16, "admissions": 16, "proton_plans": 16,
        "active_hypotheses": 16, "text_chars": 600, "short_text_chars": 240}
TEXT_MARKER = "…[{omitted} chars omitted; full text via the record's detail_ref]"


def _cap(context, legacy_key, block_key):
    """Row cap of the modern-reasoning view; other profiles keep ``CAPS[legacy_key]``."""
    if modern_reasoning((context or {}).get("profile")):
        return BLOCK_CAPS[block_key]
    return CAPS[legacy_key] if legacy_key else None


# Numeric PH-tier boundaries for the prompt view. The classifier literals live
# in trex.proton.admission.classify_parent (pH-lane source, whose content hash is
# the Proton source revision); tests cross-check both at every boundary. RMSD bounds are exclusive; iPAE never gates.
PH_TIER_THRESHOLDS = {
    "PH-P1": {"pLDDT_min": 80, "ipTM_min": 0.80, "RMSD_A_exclusive_max": 2.5},
    "PH-P2": {"pLDDT_min": 80, "ipTM_min": 0.70, "RMSD_A_exclusive_max": 3.5,
              "also_requires": "PH-P2 enabled and qualified R support (category=support)"},
}


def bounded(value, limit=16):
    """Keep exact values and attach a denominator when a collection is omitted."""
    if isinstance(value, dict):
        selected = list(value.items())[-limit:]
        return {"items": dict(selected), "shown": len(selected), "total": len(value)}
    return {"items": value[-limit:], "shown": min(len(value), limit), "total": len(value)}


def bounded_with_protected(value, protected, *, limit=16, key=None, protected_limit=None):
    """Never age pending execution out of view to make room for completed history.

    ``protected_limit`` caps the protected members themselves (newest kept); the
    omission is counted and the collection's index row lists every member.
    """
    pairs = list(value.items()) if isinstance(value, dict) else [(key(v), v) for v in value]
    guarded = [k for k, _ in pairs if k in protected]
    if protected_limit is not None and len(guarded) > protected_limit:
        guarded = guarded[-protected_limit:]
    keep = set(guarded) | {k for k, _ in pairs[-limit:]}
    selected = [(k, v) for k, v in pairs if k in keep]
    items = dict(selected) if isinstance(value, dict) else [v for _, v in selected]
    total_protected = sum(k in protected for k, _ in pairs)
    return {"items": items, "shown": len(selected), "total": len(pairs),
            "protected_shown": sum(k in protected for k, _ in selected),
            "protected_omitted": total_protected - sum(k in protected for k, _ in selected),
            "policy": "all_pending_plus_recent_history"}


def bounded_text(value, limit=None):
    """Explicitly marked narrative bound; numbers and identifiers are never passed here."""
    limit = CAPS["text_chars"] if limit is None else limit
    if not isinstance(value, str) or len(value) <= limit:
        return value
    return value[:limit] + TEXT_MARKER.format(omitted=len(value) - limit)


#: Modern-reasoning (structural) view: the windowed headline statistics, renamed so the name says the window
#: (``{w}`` = ``last<N>_records``: the newest N result records of any family, not ticks or GPU-h).
#: The archived EvidenceSummary keeps the original field names.
RECENT_WINDOW_RENAMES = (
    ("near_miss_count", "near_miss_clusters_{w}"),
    ("duplicate_fraction", "structure_duplicate_fraction_{w}"),
    ("top_bin_share", "structure_top_cluster_share_{w}"),
    ("top_bin_sample_count", "structure_clustered_records_{w}"),
    ("strict_su_sample_count", "strict_su_clustered_records_{w}"),
    ("run_su_count_delta", "new_su_clusters_{w}"),
    ("su_per_gpu_h_recent", "new_su_per_gpu_h_{w}"),
    ("recent_allocated_worker_gpu_h", "allocated_worker_gpu_h_{w}"),
)
#: Window counts the modern-reasoning view also names after the window (its cumulative counts are not windowed).
RECENT_WINDOW_COUNTS = (("near_miss_rows_recent", "near_miss_rows_{w}"), ("recent_window_records", "records_in_{w}"))
#: Every recent-window view name; ``context_blocks.block_of`` places them in W.
RECENT_WINDOW_NAMES = tuple(new for _, new in RECENT_WINDOW_RENAMES + RECENT_WINDOW_COUNTS)
#: Collections the modern-reasoning view leaves to the archive and the report. route_ledger is the
#: route table and decision_episode_memory the recent history; family aggregates stay in
#: advisory_observation_summary and novelty_credit, and full single-design rows stay in the archive
#: (diagnostic_metric_table and design_example_index are the view's compact forms).
#: execution_realization (work records, per-family starts, failure categories and runtime
#: diagnostics) stays in the EvidenceSummary; the view shows its compact execution_failure_summary,
#: and input rows keep their own family and metrics.
REPORT_ONLY_COLLECTIONS = ("route_values", "recent_ticks_history",
                           "diagnostic_metric_stats", "advisory_prediction_designs",
                           "advisory_mouse_designs", "novelty_designs", "execution_realization")
#: The modern-reasoning view's compact forms of ``diagnostic_metric_stats`` and ``design_examples``.
DIAGNOSTIC_TABLE_MEANING = ("diagnostic_metric_stats as [p25_raw, median_raw, p75_raw], raw units, grouped by the "
                            "source_families (records each) they pool; n = records pooled; metric name = prefix + "
                            "key. A pooled distribution, not one setting's outcome; no SU credit.")
DESIGN_INDEX_MEANING = ("Selected design_examples, one line each under its first role; selected_as = every role -> "
                        "rank (0 = first). Exact result ref = legend archive_id + kind + the line's local_id + "
                        "row_sha256 (row_sha256 null: no archived ref; a ref column holds the whole ref). "
                        "pLDDT/iPAE/binder_scRMSD as recorded (null = not recorded); dominant_deficit_axis = largest "
                        "strict-axis gap vs the near-pass margin (null = none).")


def _modern_view() -> bool:
    return modern_reasoning()


def recent_window_suffix(raw) -> str:
    if raw.get("recent_window_h"):  # wall-clock window
        return f"last{raw['recent_window_h']:g}h"
    size = raw.get("recent_window_size") or 60
    return f"last{size}_records"


def _recent_window_view(out, raw):
    """Self-describing window names + cumulative near-miss counts (modern-reasoning view only)."""
    w = recent_window_suffix(raw)
    for old, new in RECENT_WINDOW_RENAMES:
        if old in out:
            out[new.format(w=w)] = out.pop(old)
    for key, name in (*((old, new.format(w=w)) for old, new in RECENT_WINDOW_COUNTS),
                      ("near_miss_clusters_total", "near_miss_clusters_cumulative"),
                      ("near_miss_rows_total", "near_miss_rows_cumulative")):
        if raw.get(key) is not None:
            out[name] = raw[key]
    # The cluster counts shown are the ones the state classifier used. When the
    # near-miss-only dedup is untrusted the classifier counts 0, so the view shows null plus
    # the dedup status instead of a raw per-result count that reads as clusters.
    from .dedup_trust import near_miss_dedup_trusted
    if not near_miss_dedup_trusted(raw.get("near_miss_dedup_status"), raw.get("near_miss_dedup_coverage"),
                                   near_miss_count=raw.get("near_miss_count")):
        out[f"near_miss_clusters_{w}"] = None
        if "near_miss_clusters_cumulative" in out:
            out["near_miss_clusters_cumulative"] = None
        out["near_miss_clusters_status"] = (f"untrusted near-miss dedup ({raw.get('near_miss_dedup_status')}, "
                                            f"coverage {raw.get('near_miss_dedup_coverage')}); rows stay exact")
    return w


def _focus_work_arguments(history, context):
    """Keep scientific arguments inline; launch metadata stays in its exact receipt."""
    receipts = {digest(ref) for ref in context.get("detail_refs", [])
                if isinstance(ref, dict) and ref.get("kind") == "receipt"
                and str(ref.get("local_id", "")).startswith("execution:")
                and ref.get("archive_id") == context.get("archive_id")}
    if not receipts:
        return False
    changed = False
    for row in history.get("entries", []):
        config = row.get("configuration") or {}
        value = config.get("value")
        if (config.get("status") != "recorded" or not isinstance(value, dict)
                or not isinstance(value.get("effective_config"), dict)
                or row.get("failure") or row.get("dispatch_failures")
                or "failure" in (row.get("selected_for") or [])
                or digest(row.get("detail_ref")) not in receipts):
            continue
        args = value.get("native_overrides")
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            continue
        from .af2_models import REWARD_MODEL_OVERRIDE, drawing_selected
        hidden = ("++ckpt_path=", "++autoencoder_ckpt_path=", "++run_name=", "++job_id=",
                  *((REWARD_MODEL_OVERRIDE,) if drawing_selected() else ()))
        shown = [arg for arg in args if not arg.startswith(hidden)]
        if len(shown) < len(args):
            del value["native_overrides"]
            value["native_overrides_excerpt"] = shown
            changed = True
    return changed


def evidence_view(evidence):
    # to_jsonable of a dataclass record (dataclasses.asdict) is already a private deep copy that
    # shares nothing with the record, so a second deepcopy of the whole summary (including every
    # task_context input row) is skipped; other inputs keep the copy.
    raw = to_jsonable(evidence) if is_dataclass(evidence) else deepcopy(to_jsonable(evidence))
    scalar = ("tick_id", "target_id", "elapsed_wall_h", "remaining_wall_h", "state_label",
        "strict_count", "run_su_count", "run_su_count_delta",
        "su_per_gpu_h_recent", "duplicate_fraction", "top_bin_share", "top_bin_sample_count",
        "strict_su_sample_count", "near_miss_count",
        "recent_allocated_worker_gpu_h", "foldseek_su_status", "foldseek_su_coverage",
        "structural_diversity_profile",
        "gpu_h_since_last_su")
    out = {key: raw[key] for key in scalar if key in raw}
    out["strict_per_su_total"] = strict_per_su(evidence.strict_count, evidence.run_su_count)
    if out.get("gpu_h_since_last_su") is not None:
        out["gpu_h_since_last_su_scope"] = ("recorded process GPU-h (completed + in-flight) since the SU "
                                            "high-water mark last rose; not worker-wall GPU-h (excludes idle time)")
    modern = _modern_view()
    from .campaign_objective import configured
    su_primary = modern and configured(evidence.target_id) is not None
    if su_primary:
        # Missing worker-wall accounting remains unknown; never substitute job cost.
        for key in ("worker_wall_gpu_count", "allocated_worker_gpu_h_total",
                    "run_su_per_allocated_worker_gpu_h_total"):
            out[key] = raw.get(key)
        out["allocation_objective"] = "canonical_SU_per_live_worker_wall_GPUh"
        out["allocation_cost_scope"] = "worker allocation including idle/evaluation/advisory time; serving GPU reported separately"
    window = _recent_window_view(out, raw) if modern else None
    # The configured structural threshold is metadata, independent of recent-window statistics.
    from .diversity_profile import su_tm_threshold, tm_label
    out["structural_tm_score"] = su_tm_threshold(raw.get("structural_diversity_profile") or "legacy")
    # These collections have small, fixed method/metric domains.
    for key in ("invalid_final_health",):
        out[key] = raw.get(key, {})
    # Five-block context: under the modern-reasoning view the single route table is
    # route_ledger (with failure axes) and recent decisions are decision_episode_memory;
    # these collections stay in the archive and the report.
    report_only = tuple(key for key in REPORT_ONLY_COLLECTIONS if raw.get(key)) if modern else ()
    # One execution owner: preserve the existing selected history and the two
    # operational observations; actual starts keep their existing dispatch scope.
    # Decided here, before packing shares parent facts, so a report-only owner is never a source.
    original_execution = {} if "execution_realization" in report_only else (raw.get("execution_realization") or {})
    execution = {}
    history = original_execution.get("work_records")
    focused_arguments = False
    if isinstance(history, dict) and history:
        execution["work_records"] = history
        focused_arguments = _focus_work_arguments(history, raw.get("task_context") or {})
    by_family = {}
    for family, row in (original_execution.get("by_family") or {}).items():
        if isinstance(row, dict):
            shown = {key: copy.deepcopy(row[key]) for key in
                     ("started", "failure_categories", "runtime_diagnostics") if key in row}
            if shown:
                by_family[family] = shown
    if by_family:
        execution["by_family"] = by_family
    if execution:
        out["execution_realization"] = execution
    if "execution_realization" in report_only:
        from .execution_diagnostics import failure_summary
        summary = failure_summary(raw.get("execution_realization"))
        if summary:
            out["execution_failure_summary"] = summary
    from .evidence.route_ledger import accounting_view
    from .evidence.route_views import family_accounting
    families = family_accounting(raw)
    out["family_route_accounting"] = {
        family: accounting_view(entry)
        for family, entry in families.items()}
    from .evidence.family_comparison import compare as compare_families
    caps = (raw.get("task_context") or {}).get("capabilities") or {}
    out["family_comparison"] = compare_families(families, [f for f, c in caps.items() if isinstance(c, dict) and c.get("executable")],
                                                (raw.get("route_ledger") or {}).get("status") != "unavailable")
    if modern:
        if raw.get("route_ledger"):  # the archive keeps every route; the view applies the cap
            from .evidence.route_ledger import view as route_ledger_view
            out["route_ledger"] = route_ledger_view(raw["route_ledger"], BLOCK_CAPS["routes"])
        if raw.get("recorded_gpu_h_total") is not None:
            out["recorded_gpu_h_total"] = raw["recorded_gpu_h_total"]
            out["run_su_per_recorded_gpu_h_total"] = raw.get("run_su_per_recorded_gpu_h_total")
    # Selected-design source records remain in the summary; the model view uses
    # the task_context.input_rows selection.
    for key in ("route_values", "recent_ticks_history"):
        if key not in report_only:
            if key == "route_values":
                from .route_feedback import bounded_routes
                out[key] = bounded_routes(raw.get(key, []))
            else:
                out[key] = bounded(raw.get(key, []))
    # Show one scoped diagnostic instead of a second, differently scoped dominant
    # axis count. Original archive fields and earlier snapshots remain intact.
    axis_rows = [row["feedback"] for row in (out.get("route_values") or {}).get("items", [])
                 if isinstance(row.get("feedback"), dict)]
    if any(isinstance(row, dict) and "canonical_axis_outcomes" in row for row in axis_rows):
        for row in axis_rows:
            if isinstance(row, dict) and "canonical_axis_outcomes" in row:
                row.pop("dominant_failure_axes", None)
        out["strategy_axis_outcome_semantics"] = (
            "Per exact route and scoring protocol: complete_records counts valid completed canonical-primary records, "
            "not independent launches. all_failed_axis_counts can overlap; largest_positive_deficit_counts "
            "counts only the largest gap normalized by the existing near-pass margins, not every failing axis. "
            "An exclusive-boundary failure can have zero gap. Excluded records are not measured failures; "
            "no by_protocol entries means no qualifying observations, not zero failures.")
    for key in ("independent_evaluations",):
        if key not in report_only:
            out[key] = bounded(raw.get(key, {}))
    if modern:
        # Compact forms of two archived collections, with their exact values.
        from .evidence.diagnostic_summary import metric_table
        from .design_examples import index_view as design_index
        table = metric_table(raw.get("diagnostic_metric_stats"))
        if table:
            out["diagnostic_metric_table"] = {**table, "meaning": DIAGNOSTIC_TABLE_MEANING}
        index = design_index(raw.get("design_examples"))
        if index:
            out["design_example_index"] = {**index, "meaning": DESIGN_INDEX_MEANING}
    # Cumulative advisory R/mouse evidence (trex.observations.memory). The summary is
    # bounded per kind x generating family; the design lists are already windowed per kind.
    for key in ("advisory_observation_summary", "advisory_prediction_designs", "advisory_mouse_designs"):
        if raw.get(key) and key not in report_only:
            out[key] = raw[key]
    # The structural novelty proxy per strict/near-miss design (windowed) and the
    # secondary reported credit eligible_SU (+ complements) beside SU (trex.observations.novelty_credit).
    for key in ("novelty_credit", "novelty_designs"):
        if raw.get(key) and key not in report_only:
            out[key] = raw[key]
    # Rows held for a typed label/raw-value conflict (no SU/near-miss credit).
    if raw.get("structural_label_conflicts"):
        out["structural_label_conflicts"] = raw["structural_label_conflicts"]
    out["presentation"] = {"profile": PROFILE, "numeric_rounding": False,
        "full_summary_ref": evidence.task_context.get("summary_ref"),
        "omitted_collections": ["design_examples"],
        **({"compact_forms": {"design_example_index": "design_examples", "diagnostic_metric_table":
                              "diagnostic_metric_stats"}} if modern else {}),
        "working_examples": "task_context.input_rows (working_examples_v2)",
        # The two statistics layers have different denominators; say which is which
        # instead of letting a recency window read as the archive.
        "statistics_scope": {
            "family_route_accounting": "Whole-run counts owned_su/strict_rows/near_miss_rows are derived from "
                                      "this summary's complete route_ledger before display caps. "
                                      "Family SU/GPU-h uses sum of those routes' route_gpu_h, with unknowns preserved. "
                                      "Other family observations retain their recorded scope. Exact source: full_summary_ref.",
            "family_comparison": "Per enabled family: recorded route GPU-h, evaluated designs, strict rows, owned SU, "
                                 "SU per GPU-h and its two-sided 90% Poisson interval. best_family = the family with "
                                 ">= 1 SU and >= best_min_gpu_h recorded whose interval has the highest lower bound. "
                                 "evidence = below_best (interval upper bound < best family's lower bound), measured "
                                 "(>= 1 SU), not_ruled_out (0 SU, interval still reaches the best family's lower bound, "
                                 "or never launched), unknown (any GPU-h component unrecorded, or the route table "
                                 "unavailable). A 0 from few evaluated designs is not evidence that a family is worse.",
            **({} if "execution_realization" in report_only else {
            "execution_realization": "Recorded starts keep their existing non-chain dispatch scope. "
                             "Failure categories count whole-history raw-family failure records. "
                             "Current work_records retain the selected "
                             "recent/failure/SU union with recorded settings, outcomes, costs and exact sources "
                             "through packing. effective_config = explicit overrides (+ profile default), omitted keys run native defaults; "
                             "unrecorded upstream changes are not reconstructed. Example costs exclude idle/allocation time."}),
            **({} if modern else {"route_values": "advisory per-route SU accounting; reduced to counts under byte "
                                              "pressure"}),
            "invalid_final_health": "every archived native final of this run, broken out by rejection label and "
                                    "by family (whole-archive); the denominator is that "
                                    "family's own admitted_finals + invalid_finals, not the campaign total",
            **({"recent_record_window": (
                    f"*_{window}: the results archived in the last {raw['recent_window_h']:g} h "
                    "of first collection time, any family, with bounds in route_ledger.recent_window (UTC epoch seconds); "
                    "recent rates divide by actual allocated worker GPU-h overlapping that same interval (the "
                    "objective's denominator); *_cumulative = every archived result"
                    if raw.get("recent_window_h") else
                    f"*_{window}: the newest {raw.get('recent_window_size') or 60} result "
                    "records, any family; not ticks, not GPU-h; *_cumulative = every archived result"),
                "run_su_per_recorded_gpu_h_total": "run_su_count / recorded_gpu_h_total (GPU-h of every "
                                                  "archived job record, any family, native and canonical L)",
                "recorded_unit_costs": "Whole-archive attributed record costs: native GPU-h including failure "
                                       "records / ok native records; canonical L GPU-h / returned L records "
                                       "including failures/retries, not unique binders. Null for zero denominator "
                                       "or missing/invalid cost. Excludes pending, idle and advisory work; "
                                       "not campaign efficiency or a forecast."}
               if modern else {})},
        # Route rates/labels are SU accounting, not the allocation objective.
        **({} if modern else {"route_values_meaning": (
            "Advisory structural SU accounting per exact route (strict-only "
            f"{tm_label(out['structural_tm_score'] or TM06_THRESHOLD)} credit, "
            "SU/GPU-h, marginal_status labels). Not the campaign allocation objective; "
            "SU=0 is sparse structural feedback, not a failed route.")}),
        **({"report_only_collections": list(report_only)} if report_only else {}),
        "omission_meaning": "Not shown; not negative evidence."}
    if su_primary and not modern:
        out["presentation"]["route_values_meaning"] = (
            "Completed exact-route structural SU/cost evidence for future allocation; "
            "not the campaign worker-wall denominator. SU=0 with sparse/pending evidence is not a scientific failure.")
    for key in ("state_label", "state_label_basis"):
        out.pop(key, None)
    if focused_arguments:
        out["presentation"]["statistics_scope"]["execution_realization"] += (
            " native_overrides_excerpt omits checkpoint paths and job names/IDs.")
    return deepcopy(out)


# Advisory observation result bins kept in the prompt view (the observation ingest writes them);
# values are short labels, truncated defensively.
OBSERVATION_BINS = ("observation_kind", "protocol_id", "pose_support", "pose_label")
OBSERVATION_BIN_CHARS = 120
GEOMETRY_BINS = ("geometry_status", "geometry_scope", "geometry_configured_cleft_engaged",
                 "geometry_occupied_cleft_index", "geometry_protomers_contacted",
                 "geometry_overlap_pairs_below_severe",
                 "geometry_design_configured_cleft_engaged")
#: The three `trex.observations.novelty` campaign bins (structural axis only).
#: Declared here (not imported at module import time) so `decision_context` keeps no dependency on
#: the observation layer.
NOVELTY_BINS = ("novelty_status", "novelty_max_qtm_cov70", "novelty_top_hit")
KEEP_BINS = frozenset({"evaluation_status", "canonical_evaluation_class", "canonical_primary", "ph_admission_status",
    "evaluation_policy",
    "canonical_observation_profile", "observation_profile", "evaluation_key", "molecule_key", "failure_reason",
    # The tranche controller's identity/verification failure is a failure reason too.
    "evaluation_identity_error",
    "native_stage", "native_outcome", "failed_filters", "native_failed_filters",
    "bindcraft2_stage", "bindcraft2_failed_filters",
    "known_control", "origin_metrics", "origin_receipt_sha256", "comparison_group_id",
    "proton_lambda", "proton_solver_seed", "origin_parent_key", "root_ref", "structural_root_cluster_id",
    "proton_native_diagnostics_ref", "proton_canonical_edit_count",
    "proton_noncenter_acid_state_count",
    "proton_normalization_stability_axis", "proton_normalization_selective_axis",
    "scoring_protocol_sha256", "refilter_source_family", "af2_site_status", "af2_residue_numbering",
    # Emitted only under a binder-aligned observation profile (``*_binder_aligned``).
    # Kept so archived rows still display.
    "af2_target_aligned_binder_rmsd_A",
    "af2_target_aligned_c3_binder_rmsd_A",
    # Strict is the target-frame RMSD, so the self-aligned fit is a diagnostic: the
    # binder's own fold, independent of where the prediction put it. Always <= the
    # strict value. Short numeric string, never a strict criterion.
    "af2_self_aligned_binder_rmsd_A",
    # Interface-local PAE. Whole-target iPAE averages over all 456 trimer
    # residues; measured on 40 designs the median is 0.873 whole-target against 0.607
    # contact-region. A bin, never the strict axis.
    "af2_contact_ipae",
    # Set by the Complexa parser from the rewards CSV alone, before the archival
    # copy and before any evaluation. "1"/"0"; absent means the row could not be checked.
    # Per-family, per-launch target-copy rates are derived from this bin.
    "binder_is_target_copy",
    # The campaign's STRUCTURAL de-novo-ness proxy against natural proteins
    # (Foldseek vs PDB; not the submission filter), as a diagnostic the planner can see. SU stays
    # design-vs-design (the profile's SU TM) and strict is untouched; nothing reads these but the prompt.
    *NOVELTY_BINS,
    # Advisory observation rows: kind/protocol/R support stay visible (bounded strings).
    *OBSERVATION_BINS,
    # Bounded per-row geometry flags (review proxies, never binding evidence).
    *GEOMETRY_BINS})
# Structural campaigns: the verified binder length of the row's frozen design input (set by
# campaign_runtime.project from the tranche ledger; never for a withheld blinded row).
LENGTH_BIN = "binder_length"
#: Structural campaigns: the row's root generator family and root cluster (presentation bins set by
#: campaign_runtime.project from the snapshot's one root map).
ROOT_BINS = ("root_generator_family", "root_cluster_id")
MODERN_KEEP_BINS = KEEP_BINS | {LENGTH_BIN, *ROOT_BINS}
STATUS_BIN_CHARS = 160  # free-text status bins (e.g. "unresolved: <reason>")


def _row_bins(bins, keep=KEEP_BINS):
    out = {}
    for key, value in bins.items():
        if key not in keep:
            continue
        if isinstance(value, str) and key in OBSERVATION_BINS:
            value = value[:OBSERVATION_BIN_CHARS]
        elif isinstance(value, str) and key in {"af2_site_status", "af2_residue_numbering", "failure_reason",
                                                "evaluation_identity_error"}:
            value = bounded_text(value, STATUS_BIN_CHARS)
        out[key] = value
    return out


#: Structural campaigns: the per-row axes object when every axis meets its target with gap 0.
ALL_AXES_MET = "all_meet_target_gap_0"


def compact_progress(progress, *, modern=False):
    """Per-axis status/gaps only; thresholds, units and directions live once in the legend."""
    if not isinstance(progress, dict):
        return progress
    if progress.get("status") not in {"strict", "valid_nonstrict"}:
        return {"status": progress.get("status")}
    axes = {}
    for axis, value in (progress.get("axes") or {}).items():
        axes[axis] = {"meets_target": value.get("meets_target"), "gap_to_boundary": value.get("gap_to_boundary")}
        if value.get("exclusive_boundary_unmet"):
            axes[axis]["exclusive_boundary_unmet"] = True
    if modern and axes and all(a == {"meets_target": True, "gap_to_boundary": 0.0} for a in axes.values()):
        axes = ALL_AXES_MET  # lossless: the same object on every passing row is sent once as a name
    return {"status": progress["status"], "structural_strict_hit": progress.get("structural_strict_hit"),
            "axes": axes}


def progress_legend(profile=None, policy=None, observation_profile=None):
    from .structural_progress import PROFILE as STRUCTURAL_PROFILE
    from .evaluation_policy import thresholds
    units = {"pLDDT": "0-100", "iPAE": "PAE/31A", "binder_scRMSD": "angstrom"}
    axes = {axis: {"threshold": threshold, "direction_until_sufficient": direction, "unit": units.get(axis),
                   "boundary": "exclusive" if axis == "binder_scRMSD" else "inclusive"}
            for axis, (threshold, direction) in thresholds(policy).items()}
    if profile == STRUCTURAL_GOAL_PROFILE:
        from .campaign_profiles import rmsd_definition, structural_observation_profile
        axes["binder_scRMSD"]["definition"] = rmsd_definition(structural_observation_profile(observation_profile))
    return {"profile": STRUCTURAL_PROFILE, "axes": axes,
        "values": "raw values are in metrics; gap_to_boundary is the capped per-axis deficit (never summed)",
        "unavailable": "requires a complete canonical primary evaluation; native/advisory metrics are separate",
        "beyond_threshold_bonus": False}


def ph_tier_gaps(row):
    """Per-axis gaps to the numeric PH-tier boundaries (raw units, never summed).

    Only for a complete canonical primary L; a missing metric stays None. Gaps are
    presentation of the frozen thresholds, not an admission: the tier/status come
    from the Proton admission receipt (``ph_admission``).
    """
    if (row.get("structural_progress") or {}).get("status") not in {"strict", "valid_nonstrict"}:
        return None
    metrics = row.get("metrics") or {}
    p, ip, rmsd = metrics.get("pLDDT"), metrics.get("iptm", metrics.get("ipTM")), metrics.get("binder_scRMSD")
    numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    out = {}
    for tier, bound in PH_TIER_THRESHOLDS.items():
        if tier != "PH-P1":
            continue  # PH-P2 also needs qualified R support; its bounds are in the legend
        gaps = {"pLDDT": max(0., bound["pLDDT_min"] - p) if numeric(p) else None,
                "ipTM": max(0., bound["ipTM_min"] - ip) if numeric(ip) else None,
                "RMSD": max(0., rmsd - bound["RMSD_A_exclusive_max"]) if numeric(rmsd) else None}
        if numeric(rmsd) and rmsd == bound["RMSD_A_exclusive_max"]:
            gaps["RMSD_exclusive_boundary_unmet"] = True
        out[tier] = gaps
    return out


#: The RMSD-axis clause of the PH-tier legend (model-visible text).
PH_TIER_RMSD_AXIS_LEGEND = "the campaign strict RMSD axis (rmsd_definition of the canonical observation profile)"


def _rmsd_axis_legend(profile):
    """The RMSD-axis clause of the PH-tier legend; the same text for every profile."""
    return PH_TIER_RMSD_AXIS_LEGEND


def ph_tier_legend(profile=None):
    if profile == STRUCTURAL_GOAL_PROFILE:
        return {"status": "not_selected", "meaning": "PH admission requires a separately configured compatible optimizer contract"}
    return {"thresholds": PH_TIER_THRESHOLDS, "source": "trex.proton.admission.classify_parent (pH parent tiers)",
            "PH-P0": "strict canonical L plus common eligibility",
            "rmsd_axis": _rmsd_axis_legend(profile),
            "ipTM_scope": "aggregate target-vs-binder ipTM", "iPAE": "parent eligibility uses capability.parent_criteria",
            "gaps": "ph_tier_axis_gaps are raw-unit distances to the PH-P1 boundaries; ph_admission carries the "
                    "recorded admission tier/status (source: parent_supply.admission_detail_ref); "
                    "eligibility follows the campaign's configured admission contract"}


CAPABILITY_KEYS = ("qualification_status", "executable", "availability", "unavailable_reason", "unavailable_class",
                   "scope", "native_parameters", "output_bound_semantics", "control_support", "requires_parent_pdb",
                   "resource_class", "solver_profile_id", "desired_direction", "omitted_parameter_defaults",
                   "runtime_evidence", "limitations", "refinement_cost_model", "parent_criteria", "native_setup")


def compact_capability(cap):
    """Prompt form of one capability; ids/hashes stay in the snapshot (capability_snapshot_sha256)."""
    if not isinstance(cap, dict):
        return cap
    return {k: cap[k] for k in CAPABILITY_KEYS if k in cap}


def _compact_method(entry):
    """One method's description beside the current executable contract."""
    if not isinstance(entry, dict):
        return entry
    from .method_view import description_fields
    return {**description_fields(entry), **compact_capability(entry)}


#: The original decision conditions of the shown rows, once per batch (rows cite ``batch_id``).
BATCH_CONDITIONS = "batch_conditions"


def batch_conditions(rows, conditions):
    """``conditions`` (batch_id -> conditions) restricted to the batches of ``rows``, in its own order."""
    shown = {row.get("batch_id") for row in rows if isinstance(row, dict)}
    return {bid: value for bid, value in conditions.items() if bid in shown}


def compact_row(row, reason, keep=KEEP_BINS, *, ph_gaps=True):
    """The prompt form of one internal input row (exact metrics; no paths)."""
    out = {"ref": row["ref"], "citation_key": row.get("citation_key"), "family": row.get("family"),
           "batch_id": row.get("batch_id"), "metrics": row.get("metrics", {}),
           "bins": _row_bins(row.get("bins", {}), keep),
           "structural_progress": compact_progress(row.get("structural_progress"), modern=keep is MODERN_KEEP_BINS),
           "display_reason": reason}
    if "route_id" in row:
        out["route_id"] = row["route_id"]
    if "execution_history" in row:
        out["execution_history"] = row["execution_history"]
    if "lineage_returns" in row:
        out["lineage_returns"] = row["lineage_returns"]
    for key in ("frozen_parent", "frozen_metric_reference"):
        if key in row:
            out[key] = {"sha256": row[key]["sha256"]} if row.get(key) else None
    if "frozen_parent_basis" in row:
        out["frozen_parent_basis"] = row["frozen_parent_basis"]
    if row.get("geometry_ref"):
        out["geometry_ref"] = row["geometry_ref"]
    if row.get("advisory"):  # the design's advisory R/mouse results (receipts by detail_ref)
        out["advisory"] = row["advisory"]
    if row.get("ph_admission") is not None:
        admission = row["ph_admission"]
        out["ph_admission"] = {k: admission[k] for k in ("tier", "status", "geometry_review_status") if k in admission}
        if admission.get("reasons"):
            # Ineligible rows too; their decisive tier/policy reason comes first (campaign_runtime).
            out["ph_admission"]["reasons"] = admission["reasons"][:2]
        out["ph_admission"]["reasons_total"] = admission.get("reasons_total", len(admission.get("reasons", [])))
    from .campaign_profiles import goal_profile
    # The PH-P1 proxy is not a generic target admission definition.
    # Explicit optimizer receipts above remain visible; no new thresholds inferred.
    # No PH-P1 distances either where the frozen admission policy admits PH-P0 only.
    gaps = None if goal_profile() == STRUCTURAL_GOAL_PROFILE or not ph_gaps else ph_tier_gaps(row)
    if gaps is not None:
        out["ph_tier_axis_gaps"] = gaps
    return out


SCOPE_BINS = frozenset({"observation_profile", "canonical_observation_profile", "scoring_protocol_sha256",
                        "geometry_scope", "ph_admission_status"})


def factor_common_bins(rows):
    """Lossless: scope/provenance bins with one identical value on every shown row move to one place."""
    if len(rows) < 2:
        return {}
    keys = set.intersection(*(set(r.get("bins", {})) for r in rows)) & SCOPE_BINS
    common = {k: rows[0]["bins"][k] for k in sorted(keys)
              if all(r["bins"][k] == rows[0]["bins"][k] for r in rows[1:])}
    for row in rows:
        for key in common:
            row["bins"].pop(key, None)
    return common


def row_stub(row):
    """Minimal pageable form of a shown row (pack pressure only): exact metrics kept."""
    bins = row.get("bins") or {}
    return {"ref": row["ref"], "citation_key": row.get("citation_key"), "family": row.get("family"),
            "batch_id": row.get("batch_id"), "metrics": row.get("metrics", {}),
            **({"route_id": row["route_id"]} if "route_id" in row else {}),
            "status": (row.get("structural_progress") or {}).get("status"),
            "canonical_evaluation_class": bins.get("canonical_evaluation_class"), "observation_profile": bins.get("observation_profile"),
            **({LENGTH_BIN: bins[LENGTH_BIN]} if LENGTH_BIN in bins else {}),
            **({"execution_history": row["execution_history"]} if "execution_history" in row else {}),
            **({"lineage_return_ref": row["lineage_return_ref"]} if "lineage_return_ref" in row else {}),
            **({"advisory": row["advisory"]} if row.get("advisory") else {}),
            "display_reason": row.get("display_reason"), "stub": True}


PROTECTED_ROW_REASON = "active_question_dependency"


def protected_rows_first(rows, keep):
    """A row that is the dependency of an open question, an unfinished
    paired comparison or an execution/measurement failure is **never** removed by
    packing -- no aggregate can reconstruct it.

    Returns the surviving rows in their original order: every protected row, plus
    the first non-protected rows up to ``keep``. The result exceeds ``keep`` only
    when the protected set alone does (the byte ladder recovers elsewhere;
    ``input_rows`` is in the emergency contract).
    """
    protected = {id(r) for r in rows if r.get("display_reason") == PROTECTED_ROW_REASON}
    room = max(0, keep - len(protected))
    survivors, taken = [], 0
    for row in rows:
        if id(row) in protected:
            survivors.append(row)
        elif taken < room:
            survivors.append(row)
            taken += 1
    return survivors


def recount_protected(coverage, before, kept):
    """Honest shown/omitted after a shrink: what was dropped moves into omitted."""
    was = sum(r.get("display_reason") == PROTECTED_ROW_REASON for r in before)
    now = sum(r.get("display_reason") == PROTECTED_ROW_REASON for r in kept)
    omitted = coverage.get("protected_omitted")
    return {"protected_shown": now,
            "protected_omitted": (omitted if isinstance(omitted, int) else 0) + max(0, was - now)}


def _batch_counts(coverage):
    keys = ("dispatch_state", "admission_mode", "final_rows", "eligible_final_rows", "invalid_final_rows",
            # Which rejection this batch is paying for, not just how many.
            "invalid_final_labels",
            "unique_sequences", "primary_selected", "valid_canonical_evaluation_complete", "incomplete", "unselected_tail",
            # Include this launch's configured canonical-L quota and admitted count
            # so the model can check the reported obligation status.
            "obligation_closed", "evidence_ready", "evidence_status", "required_canonical_evaluations", "admitted_canonical_evaluations",
            "paired_canonical_evaluation_complete",
            # What the batch returned (decision episodes; campaign_runtime.project).
            "strict_canonical_evaluation_visible", "native_charged_GPU_h")
    return {k: coverage[k] for k in keys if k in coverage}


#: The per-decision outcome line, summed over the decision's batches.
EPISODE_OUTCOME_KEYS = ("final_rows", "valid_canonical_evaluation_complete", "strict_canonical_evaluation_visible", "native_charged_GPU_h")


def episode_outcome(item):
    """Sums of ``EPISODE_OUTCOME_KEYS`` over an episode's batch coverage (absent keys are not summed)."""
    coverage = list((item.get("batch_coverage") or {}).values())
    out = {}
    for key in EPISODE_OUTCOME_KEYS:
        values = [c[key] for c in coverage if isinstance(c, dict) and isinstance(c.get(key), (int, float))]
        if values:
            out[key] = round(sum(values), 4) if key == "native_charged_GPU_h" else sum(values)
    return out


def share_closed_batch_counts(batches):
    """Structural campaigns: identical closed-batch count objects are sent once in ``shared_counts`` and
    each batch names its entry (``counts_ref``); a batch with unique counts keeps them inline."""
    items = batches.get("items") or {}
    groups = {}
    for bid, summary in items.items():
        if summary.get("form") == "closed_batch_counts":
            key = digest({k: v for k, v in summary.items() if k != "form"})
            groups.setdefault(key, []).append(bid)
    shared = {}
    for bids in groups.values():
        if len(bids) < 2:
            continue
        name = f"closed_counts_{len(shared) + 1}"
        shared[name] = {k: v for k, v in items[bids[0]].items() if k != "form"}
        for bid in bids:
            items[bid] = {"form": "closed_batch_counts", "counts_ref": name}
    if shared:
        batches["shared_counts"] = shared
        batches["counts_ref_meaning"] = "counts_ref names this batches.shared_counts entry (identical counts)"


def _question_narrative(question):
    return {"description": question.get("description"),
            **{key: question[key] for key in ("proposals", "comparison_refs") if key in question}}


def compact_episode(item):
    refs = CAPS["episode_refs"]
    actions = item.get("actions", [])
    return {"decision_id": item["decision_id"], "detail_ref": item["detail_ref"],
            **({"reference_origin": item["reference_origin"]} if item.get("reference_origin") else {}),
            "source_snapshot_id": item.get("source_snapshot_id"), "status": item["status"],
            "retention_reasons": item.get("retention_reasons", []),
            "questions": [{"batch_id": q.get("batch_id"), "intent": q.get("intent"),
                           **({"reference_origin": q["reference_origin"]} if q.get("reference_origin") else {}),
                           **_question_narrative(q)}
                          for q in item.get("questions", [])[:refs]],
            "actions": [{"action": a["action"], "subject_kind": a["subject_ref"].get("kind"),
                         "subject_local_id": a["subject_ref"].get("local_id"),
                         "reason": a.get("reason"), "reason_refs": a.get("reason_refs", [])} for a in actions[:4]],
            "action_count": len(actions), "families": item.get("families", []),
            "batch_coverage": {bid: _batch_counts(c) for bid, c in (item.get("batch_coverage") or {}).items()},
            "outcome_ref_count": len(item.get("outcome_refs", [])),
            "failure_refs": item.get("failure_refs", [])[:refs],
            "failure_ref_count": len(item.get("failure_refs", [])),
            "failure_counts": item.get("failure_counts"),
            "dependency_count": len(item.get("dependencies", [])),
            "unresolved_refs": item.get("unresolved_refs", [])[:refs],
            "unresolved_ref_count": len(item.get("unresolved_refs", [])),
            "has_execution_or_measurement_failure": item.get("has_execution_or_measurement_failure")}


def episode_stub(item):
    stub = {"decision_id": item["decision_id"], "detail_ref": item["detail_ref"], "status": item["status"],
            "retention_reasons": item.get("retention_reasons", []), "families": item.get("families", []),
            "questions": item.get("questions", []),
            "has_execution_or_measurement_failure": item.get("has_execution_or_measurement_failure"),
            "failure_ref_count": item.get("failure_ref_count", len(item.get("failure_refs", []))), "stub": True}
    outcome = item.get("outcome") or episode_outcome(item)
    if outcome:  # a stub still says what the decision returned
        stub["outcome"] = outcome
    return stub


#: Request-receipt lists shown in full up to this length; longer lists are shown as counts
#: (the question's detail_ref and the ledger keep every member).
RECEIPT_LIST_SHOWN = 8
_RECEIPT_LISTS = {"obligation_ids": "obligation_count", "receipt_refs": "completed_receipt_count",
                  "paired_inadmissible_design_keys": "paired_inadmissible_count"}


def receipts_view(receipts):
    """LLM view of request receipts: status and counts always; member lists only when short."""
    out = []
    for receipt in receipts or []:
        row = {k: v for k, v in receipt.items() if k not in _RECEIPT_LISTS}
        for key, count in _RECEIPT_LISTS.items():
            if key in receipt:
                row[count] = len(receipt[key])
                if len(receipt[key]) <= RECEIPT_LIST_SHOWN:
                    row[key] = receipt[key]
        out.append(row)
    return out


def _receipt_fields(question):
    return {**({"observation_request_status": question["observation_request_status"]}
               if "observation_request_status" in question else {}),
            **({"request_receipts": receipts_view(question["request_receipts"])}
               if "request_receipts" in question else {})}


QUESTION_OUTCOME_MEANING = ("outcome counts the question's own launches, not controller copies: pending = unfinished "
                            "(numbers partial); gpu_h = native + canonical evaluation (null unknown); evaluated; "
                            "strict; su = owned, as route_ledger.")


def compact_question(question):
    deps = question.get("dependencies", [])
    unresolved = question.get("unresolved_dependencies", [])
    cap = CAPS["question_dependencies"]
    return {"hypothesis_id": question.get("hypothesis_id"), "detail_ref": question.get("detail_ref"),
            **{k: question[k] for k in ("assessment_evidence_signature", "scientific_assessment", "outcome") if k in question},
            "intent": question.get("intent"),
            **_question_narrative(question),
            **({"reference_origin": question["reference_origin"]} if question.get("reference_origin") else {}),
            **_receipt_fields(question),
            "retention_reason": question.get("retention_reason"),
            "dependencies": deps[:cap], "dependency_count": len(deps),
            "unresolved_dependencies": unresolved[:cap], "unresolved_dependency_count": len(unresolved)}


def question_stub(question):
    return {"hypothesis_id": question.get("hypothesis_id"), "detail_ref": question.get("detail_ref"),
            **{k: question[k] for k in ("assessment_evidence_signature", "scientific_assessment", "outcome") if k in question},
            "intent": question.get("intent"), "retention_reason": question.get("retention_reason"),
            **_receipt_fields(question),
            **_question_narrative(question),
            "dependency_count": question.get("dependency_count", len(question.get("dependencies", []))),
            "stub": True}


def hypothesis_stub(card, detail_refs=None):
    """Compact current card; detail_ref resolves its immutable complete source."""
    hid = card.get("hypothesis_id")
    return {"hypothesis_id": hid, "detail_ref": (detail_refs or {}).get(hid),
            "intent": card.get("intent"), "tick_created": card.get("tick_created"),
            **({"reference_origin": card["reference_origin"]} if card.get("reference_origin") else {}),
            **_question_narrative(card),
            "comparison_ref_count": len(card.get("comparison_refs") or []),
            "requested_observation_count": len(card.get("requested_observations") or [])}


def active_hypothesis_view(cards, context):
    """Bounded stubs of active cards; detail_ref names the immutable full card."""
    detail = {q.get("hypothesis_id"): q.get("detail_ref") for q in context.get("active_question_memory", [])}
    cards = list(cards or [])
    shown = cards[-_cap(context, "active_hypotheses", "open_questions"):]
    return {"items": [hypothesis_stub(c, detail) for c in shown], "shown": len(shown), "total": len(cards),
            "omitted": len(cards) - len(shown),
            "policy": "stub_of_each_active_card_newest_last"}


# Paired Proton presentation: center tokens, mechanism and the sign rule.
SIGN_RULES = {
    "low_pH_OFF": ("selective_energy = sum over pinned centers of E(target token) - mean E(comparison token) in the "
                   "fixed complex; lower = stronger model preference for the target token. low_pH_OFF pins the "
                   "neutral-pH state (HIS-S, ASP-D, GLU-D) against the acidic state, so a LOWER selective_energy means "
                   "a stronger preference for the neutral/deprotonated center. Compare only within the matched group; "
                   "it is not a pKa, transition pH, KD or binding energy."),
    "low_pH_ON": ("selective_energy = sum over pinned centers of E(target token) - mean E(comparison token) in the "
                  "fixed complex; lower = stronger model preference for the target token. low_pH_ON pins the "
                  "protonated state (HIS-P, ASP-P, GLU-P), so a LOWER selective_energy means a stronger preference "
                  "for the protonated center. Compare only within the matched group; it is not a pKa, transition pH, "
                  "KD or binding energy."),
}


SHORT_SIGN_RULES = {"low_pH_OFF": "lower selective_energy = stronger model preference for the neutral/deprotonated center",
                    "low_pH_ON": "lower selective_energy = stronger model preference for the protonated center"}


def proton_semantics(solver_profile_id, family, *, request=None):
    """Center tokens and mechanism of a frozen solver profile (verified equal to every loaded plan's)."""
    try:
        from .proton.profiles import ACIDIC_ON_PROFILE_ID, profile, tokens, request_profile
        value = request_profile(request)[0] if request else profile(solver_profile_id or ACIDIC_ON_PROFILE_ID)
        return {"center_tokens": tokens(value, family), "mechanism_hypothesis": value["mechanism_hypothesis"],
                "desired_direction": value["desired_direction"],
                "selective_energy_sign_rule": SIGN_RULES.get(value["desired_direction"])}
    except (ImportError, ValueError, KeyError, TypeError) as exc:
        return {"center_tokens": None, "mechanism_hypothesis": None,
                "semantics_unavailable": f"{type(exc).__name__}: {exc}"[:200]}


GROUP_KEYS = {"comparison_group_id", "parent_ref", "parent_admission", "original", "family",
              "pinned_baseline", "center", "mask", "normalization", "pareto_diagnostic",
              "coverage", "experimental_pH_selectivity", "expansion_enabled",
              "retention_and_Pareto_status", "detail_ref", "requested_interpretation",
              # Frozen-tau state, Stage A/B, direction/profile, typed group failure.
              "tau_status", "stage", "desired_direction", "solver_profile_id", "status", "reason",
              # What was pinned and how to read selective_energy.
              "center_tokens", "mechanism_hypothesis", "center_tokens_status",
              # Blinding counts (no lambda>0 values) and the per-arm acid-state summary.
              "blinding", "noncenter_acid_state_tokens",
              # An executed group stays visible when its parent's admission evidence changed.
              "parent_admission_current", "parent_admission_change"}
ARM_KEYS = {"lambda", "solver_seed", "native_status", "canonical_evaluation_status", "canonical_evaluation_metrics", "scores",
            "canonical_edit_count", "actual_mutations", "molecule_key", "canonical_primary",
            "canonical_evaluation_receipt_ref", "retention_diagnostic",
            "matched_lambda0_contrast",
            # Expansion conditions incl. child geometry; over-cap arms keep their reason.
            "expansion_eligibility", "child_geometry", "inadmissible_reason", "canonical_edit_cap",
            # Blinded (withheld) marker and the non-center acid-state diagnostic.
            "canonical_evaluation_blinded", "noncenter_acid_state_tokens"}


def compact_group(group, reasons):
    out = {k: v for k, v in group.items() if k in GROUP_KEYS}
    # One source: paired evidence derives center tokens from the frozen solver
    # profile exactly as ``proton_semantics``; a group without the field (e.g. unavailable)
    # gets the same derivation here. An explicit None (plan tokens unverified) stays None.
    if "center_tokens" not in out and group.get("family"):
        semantics = proton_semantics(group.get("solver_profile_id"), group.get("family"))
        out.update({k: v for k, v in semantics.items() if k in {"center_tokens", "mechanism_hypothesis"}})
    out["arms"] = []
    for arm in group.get("arms", []):
        compact = {k: v for k, v in arm.items() if k in ARM_KEYS}
        mutations = compact.get("actual_mutations")
        if isinstance(mutations, list) and len(mutations) > CAPS["arm_mutations"]:
            compact["actual_mutations"] = mutations[:CAPS["arm_mutations"]]
            compact["actual_mutation_count"] = len(mutations)
        out["arms"].append(compact)
    out["arm_detail"] = "source_ref/design_key and full arms: detail_ref row"
    out["retention_reasons"] = reasons
    return out


def group_stub(group):
    return {k: group.get(k) for k in ("comparison_group_id", "detail_ref", "family", "stage",
                                      "status", "desired_direction", "retention_reasons", "requested_interpretation")} | {
        "blinding_status": (group.get("blinding") or {}).get("status"),
        "paired_canonical_evaluation_complete": (group.get("coverage") or {}).get("paired_canonical_evaluation_complete"),
        "arm_count": len(group.get("arms", [])), "stub": True}


def compact_plan(plan):
    from .proton.contracts import execution_metadata
    execution = plan.get("proton_execution") or {}
    profile_id = execution_metadata(execution)["solver_profile_id"] or plan.get("solver_profile_id")
    semantics = proton_semantics(profile_id, plan.get("family"),
        request=execution.get("request") if (execution.get("request") or {}).get("solver_profile_payload") else None)
    return {"center_plan_id": plan.get("center_plan_id"), "parent_ref": plan.get("parent_ref"),
            "family": plan.get("family"), "stage": plan.get("stage"),
            "reservation_status": plan.get("reservation_status"),
            "origin_parent_key": plan.get("origin_parent_key"),
            "parent_admission": {k: (plan.get("parent_admission") or {}).get(k) for k in ("tier", "status")},
            "solver_profile_id": profile_id or "proton_acidic_on_target_frame",
            "comparison_group_id": execution.get("comparison_group_id"),
            "center_tokens": semantics.get("center_tokens"),
            "mechanism_hypothesis": semantics.get("mechanism_hypothesis"),
            "desired_direction": semantics.get("desired_direction")}


def _protected_rows(questions, episodes):
    """Ordered dependency refs: pending execution, active questions, then failure receipts."""
    ordered = []
    for episode in episodes:
        if episode["status"] == "unresolved":
            ordered.extend(episode.get("dependencies", []))
    for question in sorted(questions, key=lambda q: q.get("retention_reason") != "pending_execution"):
        if question.get("retention_reason") in {"archived_assessment", "archived_question"}:
            continue  # indexed archived interpretation, not a current decision dependency
        ordered.extend(question.get("dependencies", []))
        ordered.extend((question.get("scientific_assessment") or {}).get("prior_contrary_refs", []))
    for episode in reversed(episodes):
        if episode["status"] == "unresolved" or episode.get("has_execution_or_measurement_failure"):
            ordered.extend(episode.get("failure_refs", []))
    out = []
    for ref in ordered:
        if digest(ref) not in out:
            out.append(digest(ref))
    return out


def detail_ref_catalog(all_refs, shown_refs, rows, indexes):
    """Constant-size stand-in for the full `detail_refs` enumeration.

    Enumerating every ref would grow the request by one entry per archived record, so the
    transmitted form is the load-bearing refs (shown separately in ``task_context.detail_refs``)
    plus this digest: how many refs exist and their breakdown by kind and -- for result rows --
    by generator family. The immutable ``context_indexes.input_rows`` row lists every result
    with its complete typed ref; a ref carries ``row_sha256`` and therefore can never be
    constructed by the model, only copied from something it was shown.
    """
    shown_keys = {digest(r) for r in shown_refs}
    by_kind, by_family = {}, {}
    for ref in all_refs:
        kind = (ref or {}).get("kind") or "unknown"
        by_kind[kind] = by_kind.get(kind, 0) + 1
    for row in rows or []:
        family = row.get("family") or "unknown"
        by_family[family] = by_family.get(family, 0) + 1
    return {
        "total": len(all_refs), "shown_in_detail_refs": len(shown_refs),
        "omitted": max(0, len(all_refs) - sum(1 for r in all_refs if digest(r) in shown_keys)),
        "by_kind": dict(sorted(by_kind.items())),
        "result_rows_by_family": dict(sorted(by_family.items())),
        "ref_shape": {"archive_id": "this archive_id", "kind": "result|hypothesis|receipt|evidence",
                      "local_id": "the record's local id", "row_sha256": "the row hash, copied exactly"},
        "shown_selection": ("summary_ref, every context index, the static refs, the shown input rows, and every ref "
                            "an open question, an unfinished paired comparison, a retained decision episode or a "
                            "rejection receipt depends on"),
        "index_ref": (indexes or {}).get("input_rows"),
        "meaning": "A census of this snapshot's refs, not a ranking, a shortlist or a failure list."}


def prompt_view(context):
    from .context_profiles import efficient, uses_evidence_links
    protect_all = efficient(context)
    from .target_context_view import normalize_owned_context
    from .method_view import merge_method_view
    view = normalize_owned_context(merge_method_view(context))
    from .campaign_objective import goal_for_prompt
    if "goal" in view:
        view["goal"] = goal_for_prompt(view["goal"])
    from .prior_claims import normalize_prior_claims
    if "reviewed_priors" in view:
        view["reviewed_priors"] = normalize_prior_claims(view["reviewed_priors"],
            goal_ids=[goal["id"] for goal in (view.get("goal") or {}).get("secondary_goals", [])])
    for capability in (view.get("methods") or {}).values():
        if isinstance(capability, dict):
            capability.pop("operator_id", None)
            capability.pop("lane_id", None)
    rows = view.get("input_rows", [])
    parents = view.get("parent_supply", {}).get("parents", [])
    admitted = {digest(p["ref"]) for p in parents if p.get("admission", {}).get("status") == "admissible"}
    questions = view.get("active_question_memory", [])
    indexes = context.get("context_indexes") or {}
    from .decision_memory import working_episodes
    episodes = working_episodes(view.get("decision_episode_memory", []),
                                limit=_cap(context, None, "recent_decisions") or 16)
    # Base cap: open work first, latest failure, then recency. The efficiency
    # profile below exempts mandatory episodes and fails explicitly on overflow.
    rank = {"unresolved_episode": 0, "latest_route_operational_failure": 1, "recent_episode": 2}
    ordered = sorted(enumerate(episodes["items"]),
                     key=lambda pair: (min(rank[r] for r in pair[1]["retention_reasons"]), -pair[0]))
    keep = {index for index, _ in ordered[:CAPS["episodes"]]}
    if protect_all:
        keep.update(index for index, item in ordered
                    if item["status"] == "unresolved" or
                    "latest_route_operational_failure" in item["retention_reasons"])
    shown_episodes = [item for index, item in enumerate(episodes["items"]) if index in keep]
    episodes.update(items=[compact_episode(item) for item in shown_episodes], shown=len(shown_episodes),
                    omitted=episodes["total"] - len(shown_episodes),
                    retained_but_capped=len(episodes["items"]) - len(shown_episodes),
                    index_ref=indexes.get("decision_episodes"),
                    item_form="compact; outcome refs are counted here and listed in the episode detail_ref row")
    view["decision_episode_memory"] = episodes
    # Protect only refs of unresolved work, active questions and the failing
    # obligations themselves, never every outcome of a failure-bearing episode.
    ordered_refs = _protected_rows(questions, shown_episodes)
    available = {digest(r["ref"]) for r in rows}
    present = [key for key in ordered_refs if key in available]
    dependencies = set(present if protect_all else present[:CAPS["protected_input_rows"]])
    comparison_refs = set(ordered_refs)  # paired groups: any active dependency, shown as a row or not
    omitted_protected = [] if protect_all else present[CAPS["protected_input_rows"]:]
    by_key = {digest(r["ref"]): r for r in rows}
    from .evidence_selection import select_examples
    priority = None
    if modern_reasoning(context.get("profile")):
        # Structural: one evidence-first order over every row; the
        # head is shown in full, the next rows as exact index entries (trex.llm.row_priority).
        from .llm import row_priority
        from .llm.context_limits import context_limits
        diverse = uses_evidence_links(context)
        priority = row_priority.priority_order(rows, dependencies, admitted=admitted, diverse=diverse)
        # 24 for structural (target-frame keeps LIMITS 16), the hard cap; 8 full rows within it.
        cap = min(context_limits(context.get("profile"))["full_row_cap"], BLOCK_CAPS["full_rows"])
        head = max(sum(cls == "protected" for _, cls, _ in priority), cap)
        chosen = [row for row, _, _ in priority[:head]]
        selection_reasons = {digest(row["ref"]): row_priority.REASONS[cls] for row, cls, _ in priority[:head]}
        selection_receipt = row_priority.selection_receipt(rows, dependencies, chosen, admitted=admitted,
                                                           full_row_cap=cap, diverse=diverse)
    else:
        chosen, selection_reasons, selection_receipt = select_examples(
            rows, dependencies=dependencies, admitted=admitted, limit=LIMITS["input_rows"])
    keep_bins = MODERN_KEEP_BINS if modern_reasoning(context.get("profile")) else KEEP_BINS
    # Rows show PH-tier gaps whenever the Proton capability is present.
    proton_entry = (view.get("methods") or {}).get("proton_pottsmpnn_redesign")
    ph_gaps = bool(proton_entry)
    view["input_rows"] = [compact_row(row, selection_reasons[digest(row["ref"])], keep_bins, ph_gaps=ph_gaps)
                          for row in chosen]
    if priority is not None:
        view["input_rows"] = [row_priority.annotate(shown, info) for shown, (_, _, info) in
                              zip(view["input_rows"], priority[:len(chosen)])]
        view["input_row_index"] = row_priority.index_view(context["archive_id"], priority[len(chosen):], diverse=diverse)
    conditions = {row["batch_id"]: row["requested_interpretation"] for row in chosen
                  if row.get("batch_id") is not None and "requested_interpretation" in row}
    if conditions:
        view[BATCH_CONDITIONS] = conditions
    view["input_row_coverage"] = {"shown": len(chosen), "available_in_internal_view": len(rows),
        "total": context["input_row_coverage"]["total"],
        "protected_shown": sum(digest(r["ref"]) in dependencies for r in chosen),
        "protected_omitted": len(omitted_protected),
        "omitted_protected_refs": [by_key[k]["ref"] for k in omitted_protected[:CAPS["episode_refs"]]],
        "index_ref": indexes.get("input_rows"),
        "policy": selection_receipt["profile"], "selection_receipt": selection_receipt,
        **({"priority": row_priority.coverage(selection_receipt, view["input_rows"], view["input_row_index"])}
           if priority is not None else {}),
        # Placement: the structural packer moves this legend into the system-prompt STATIC CONTEXT block.
        "row_legend": {"structural_progress": progress_legend(context.get("profile"),
            from_document(context['resolved_evaluation_policy']).values
            if context.get('resolved_evaluation_policy') else None,
            observation_profile=(context.get('resolved_evaluation_policy') or {}).get('observation_profile')),
                       **({"ph_tiers": ph_tier_legend(context.get("profile"))} if proton_entry else {}),
                       "geometry_bins": ("geometry_* bins copy the current geometry receipt (geometry_ref) for the "
                                         "canonical L prediction: configured_cleft_engaged/occupied_cleft_index "
                                         "(0 = configured cleft, 1-2 = its C3 images), protomers_contacted, "
                                         "descriptive contacts and distances; "
                                         "no geometry admission veto" if context.get("profile") != STRUCTURAL_GOAL_PROFILE else
                                         "Only configured geometry receipts supply geometry diagnostics; no assumed symmetry or cleft."),
                       "batch_id": ("subject batch of the native final or its canonical L row (evaluate_more subject); "
                                    "its original decision conditions are batch_conditions[batch_id]"),
                       "interpretation": ("Metrics retain their native/canonical names; parent eligibility uses "
                                          "configured quality floor and exact input identity.")}}
    if "geometry_reviews" not in context:
        view["input_row_coverage"]["row_legend"].pop("geometry_bins", None)
    refs = context.get("detail_refs", [])
    dependency_catalog = [r for r in refs if digest(r) in dependencies]
    rejections = context.get("previous_rejections")
    rejections = rejections.get("items", []) if isinstance(rejections, dict) else rejections or []
    shown_questions = sorted(((i, q) for i, q in enumerate(questions)
                              if q.get("retention_reason") not in {"archived_assessment", "archived_question"}),
                             key=lambda pair: (pair[1].get("retention_reason") != "pending_execution", -pair[0]))
    keep_q = {index for index, _ in shown_questions[:_cap(context, "questions", "open_questions")]}
    if protect_all:
        keep_q.update(index for index, question in shown_questions
                      if question.get("retention_reason") == "pending_execution")
    view["active_question_memory"] = [compact_question(q) for i, q in enumerate(questions) if i in keep_q]
    view["active_question_coverage"] = {"shown": len(keep_q), "total": len(questions),
        "omitted": len(questions) - len(keep_q), "index_ref": indexes.get("active_questions"),
        "meaning": "Recorded questions/interpretations, not approval, execution or experimental evidence. "
                   + QUESTION_OUTCOME_MEANING}
    # The catalogue does not enumerate every ref (that would add a ~206 B entry per
    # archived record to every request). The load-bearing refs are kept -- the summary,
    # every index, the static refs, the shown rows, and anything an open question, an
    # unfinished paired comparison, a retained episode or a rejection receipt depends on --
    # and the rest is summarised by `presentation.detail_ref_catalog`, a constant-size
    # digest. A ref cannot be invented (row_sha256 is part of it); it is only copied.
    catalog = {digest(r): r for r in [context["summary_ref"],
        *[q["detail_ref"] for q in view["active_question_memory"] if q.get("detail_ref")],
        *[e["detail_ref"] for e in episodes["items"]],
        *[r["detail_ref"] for r in rejections if isinstance(r, dict) and r.get("detail_ref")],
        *[ref for ref in indexes.values() if ref],
        *[ref for ref in (context.get("static_context_refs") or {}).values() if ref],
        *dependency_catalog, *[r["ref"] for r in chosen]]}
    for row in chosen:
        history_ref = (row.get("execution_history") or {}).get("detail_ref")
        if history_ref:
            catalog[digest(history_ref)] = history_ref
    lineage_shared = {}
    for row in view["input_rows"]:
        summary = row.pop("lineage_returns", None)
        if summary:
            ref = summary["detail_ref"]
            row["lineage_return_ref"] = ref
            lineage_shared[ref["local_id"]] = summary
            catalog[digest(ref)] = ref
    if lineage_shared:
        view["lineage_return_summaries"] = {"items": lineage_shared,
            "meaning": "Each item applies to all rows naming its exact lineage_return_ref. "
                       "Cumulative and last up to 3 launches by recorded approval time (including pending); "
                       "same-root launches are not independent replicates. Strict rows are not unique sequences. "
                       "Owned SU uses current strict-only clusters; null means incomplete/untrusted coverage. "
                       "Costs are recorded native + canonical L process GPU-h, excluding idle/advisory/unrecorded work. "
                       "Do not sum recent and total; a new launch does not reset lineage history."}
    view["detail_refs"] = list(catalog.values())
    view["input_row_coverage"]["common_bins"] = factor_common_bins(view["input_rows"])
    view["methods"] = {family: _compact_method(cap) for family, cap in view.get("methods", {}).items()}
    from .campaign_contract import observation_protocol_view
    view["observation_protocols"] = observation_protocol_view(context)
    target = view.get("target", {})
    mapping = target.pop("residue_mapping", None)
    if mapping is not None:
        target["residue_mapping_count"] = len(mapping)
        target["mapping_detail_omitted"] = True
    batches = context["evaluation_state"]["batches"]
    protected_batches = {k for k, b in batches.items() if not b.get("obligation_closed", True)}
    protected_batches.update(k for k, lease in context.get("leases", {}).items()
                             if lease.get("dispatch_state") in {"reserved", "claimed"})
    protected_rounds = set(context["evaluation_state"].get("barrier", {}).get("open_round_ids", []))
    caps = {"limit": CAPS["batches_recent"], "protected_limit": CAPS["batches_protected"]}
    for kind in ("batches", "rounds"):
        if kind not in view["subjects"]:  # a context may list no round subjects
            continue
        view["subjects"][kind] = bounded_with_protected(view["subjects"][kind],
            protected_batches if kind == "batches" else protected_rounds, key=lambda ref: ref["local_id"], **caps)
    view["leases"] = bounded_with_protected(view["leases"], protected_batches, **caps)
    shown_batches = bounded_with_protected(view["evaluation_state"]["batches"], protected_batches, **caps)
    # Closed history batches: counts only; open/reserved batches keep their full summary.
    shown_batches["items"] = {bid: (summary if bid in protected_batches else
                                    {**_batch_counts(summary), "form": "closed_batch_counts"})
                              for bid, summary in shown_batches["items"].items()}
    if modern_reasoning(context.get("profile")):
        share_closed_batch_counts(shown_batches)
    view["evaluation_state"]["batches"] = shown_batches
    supply = view.get("parent_supply", {})
    supply.pop("near_miss_axis_deficits", None)
    if "supply_signals" in view:
        # PH supply is rendered once, status-bearing, in supply_signals.ph;
        # the lane's detailed admission counts stay in supply_signals.ph_admission_detail.
        for key in ("PH_admissible_parent_count", "PH_admissible_parent_count_source",
                    "PH_admissible_distinct_roots", "pilot_coverage_shortfall", "known_root_clusters",
                    "supply_summary"):
            supply.pop(key, None)
        supply["status_bearing_supply"] = "task_context.supply_signals"
    if "parents" in supply:
        supply["parents"] = bounded(supply["parents"])
    # pH lane projection: lane_status/lane_reasons, admission_counts
    # and pilot_budget are shown whole; per-parent admissions are bounded with
    # admissible parents protected (capped; the admission receipt lists all).
    if isinstance(supply.get("admissions"), list):
        admissible = {a.get("parent_key") for a in supply["admissions"] if a.get("status") == "admissible"}
        supply["admissions"] = bounded_with_protected(supply["admissions"], admissible,
                                                      key=lambda a: a.get("parent_key"),
                                                      protected_limit=CAPS["admissions"])
    # Registry fields: unavailable items keep `stale`/`reservation_status` and an
    # already-reserved one is never aged out; retired plans and preparation jobs are
    # bounded; pilot_budget (pilot_status, existing_stage_A_blocks_in_ledger,
    # new_blocks_to_reserve) and the PH count source/registered count pass whole.
    if isinstance(supply.get("unavailable_registry_items"), list):
        items = supply["unavailable_registry_items"]
        reserved = {i for i, item in enumerate(items)
                    if isinstance(item, dict) and item.get("reservation_status") == "already_reserved"}
        kept = bounded_with_protected(dict(enumerate(items)), reserved, protected_limit=CAPS["admissions"])
        supply["unavailable_registry_items"] = {
            **kept, "items": list(kept["items"].values()),
            "stale_total": sum(bool(isinstance(item, dict) and item.get("stale")) for item in items)}
    if isinstance(supply.get("retired_center_plans"), list):
        supply["retired_center_plans"] = bounded(supply["retired_center_plans"])
    preparation = supply.get("stage_A_preparation")
    if isinstance(preparation, dict) and isinstance(preparation.get("jobs"), list):
        preparation["jobs"] = bounded(preparation["jobs"])
    if any(key in supply for key in ("lane_status", "supply_summary", "pilot_budget")):
        # The optional lane's capability state next to the registry lane state.
        cap = (view.get("methods") or {}).get("proton_pottsmpnn_redesign")
        supply["lane_capability"] = None if not isinstance(cap, dict) else {
            key: cap.get(key) for key in ("qualification_status", "executable", "availability",
                                          "unavailable_reason", "unavailable_class")}
        supply["lane_projection_meaning"] = (
            "pH redesign lane state from the Proton registry: lane_status/lane_reasons (unavailable is lane-level), "
            "lane_capability (qualification/runtime state of the optional lane; core methods are unaffected), "
            "admission_counts/admissions (numeric tier plus configured eligibility status), "
            "supply_signals.ph (measured|unknown, the one PH supply), pilot_budget (commitment check, not a "
            "forecast or grant), unavailable_registry_items (stale = prepared under other Proton source), "
            "retired_center_plans (never offered) and stage_A_preparation (controller-prepared center plans). "
            "Experimental pH selectivity is unmeasured.")
    signals = view.get("supply_signals")
    lane_summary = (context.get("parent_supply") or {}).get("supply_summary") or {}
    if isinstance(signals, dict) and lane_summary:
        parents_detail = lane_summary.get("PH_admissible_parents") or {}
        signals["ph_admission_detail"] = {k: parents_detail.get(k) for k in (
            "by_tier", "canonical_evaluations_assessed", "by_admission_status")
            if k in parents_detail}
    # Pending/selected comparisons cannot disappear behind the recent-group cap.
    if "paired_proton_groups" in view:
        groups = view["paired_proton_groups"]
        compact, protected_list = [], []
        for index, group in enumerate(groups):
            group_refs = [group.get("detail_ref"), group.get("parent_ref")]
            group_refs.extend(arm.get(key) for arm in group.get("arms", [])
                              for key in ("source_ref", "canonical_evaluation_receipt_ref"))
            reasons = []
            if group.get("coverage", {}).get("paired_canonical_evaluation_complete") is not True:
                reasons.append("incomplete_paired_evidence")
            if any(digest(ref) in comparison_refs for ref in group_refs if ref):
                reasons.append("active_comparison_dependency")
            if reasons:
                protected_list.append(index)
            recent = index >= len(groups) - CAPS["paired_groups_recent"]
            if recent:
                reasons.append("recent_group")
            compact.append((index, reasons))
        protected_keep = set(protected_list[-CAPS["paired_groups_protected"]:])
        selected = [(index, reasons) for index, reasons in compact
                    if index in protected_keep or "recent_group" in reasons]
        items = []
        for index, reasons in selected:
            items.append(compact_group(groups[index], reasons))
            if groups[index].get("detail_ref"):
                catalog[digest(groups[index]["detail_ref"])] = groups[index]["detail_ref"]
        view["detail_refs"] = list(catalog.values())
        directions = {g.get("desired_direction") for g in groups if g.get("desired_direction")}
        view["paired_proton_groups"] = {"items": items, "shown": len(items), "total": len(groups),
            "omitted": len(groups) - len(items),
            "protected_shown": sum(index in protected_keep for index, _ in selected),
            "protected_omitted": len(protected_list) - len(protected_keep),
            "index_ref": indexes.get("paired_proton_groups"),
            "selective_energy_sign_rule": {d: SIGN_RULES.get(d) for d in sorted(directions)},
            "policy": "incomplete_and_active_comparisons_capped_plus_four_recent_groups"}
    if "proton_plans" in view:
        plans = view["proton_plans"]
        shown = plans[-CAPS["proton_plans"]:]
        directions = {p.get("desired_direction") for p in (compact_plan(x) for x in shown)} - {None}
        view["proton_plans"] = {"items": [compact_plan(p) for p in shown], "shown": len(shown),
            "total": len(plans), "omitted": len(plans) - len(shown),
            "selective_energy_sign_rule": {d: SIGN_RULES.get(d) for d in sorted(directions)},
            "form": "center plan identity/tokens; execution paths stay controller-side"}
    view["presentation"] = {"profile": PROFILE, "limits": LIMITS,
        "caps": {key: value for key, value in CAPS.items() if key != "proton_plans" or key in view},
        "detail_catalog_shown": len(view["detail_refs"]), "detail_catalog_total": len(refs),
        "detail_ref_catalog": detail_ref_catalog(refs, view["detail_refs"], rows, indexes),
        "full_context_sha256": context["context_sha256"],
        "context_indexes": indexes, "static_context_refs": context.get("static_context_refs") or {}}
    view.pop("context_indexes", None)
    view.pop("static_context_refs", None)
    declared_policy = context.get('resolved_evaluation_policy')
    if declared_policy is not None:
        # Full numerical values travel once. Rows keep an identity hash; the
        # archive/snapshot retains their complete immutable policy bindings.
        import json
        view['resolved_evaluation_policy'] = declared_policy
        for row in view['input_rows']:
            raw = row['bins'].pop('evaluation_policy', None)
            if raw is not None:
                recorded = from_document(json.loads(raw)).document()
                if recorded != declared_policy:
                    raise ValueError('Context row and campaign strict policies differ')
                row['bins']['evaluation_policy_sha256'] = recorded['sha256']
    view["presentation_sha256"] = digest(view)
    return deepcopy(view)


# ---------------------------------------------------------------------------
# Packed core: the smallest decision view, used only when a request
# would otherwise exceed the ceiling. Every reduced member
# keeps an exact ref (detail_ref / index_ref / static ref).
# ---------------------------------------------------------------------------

CORE_CAPS = {"rows": 6, "episodes": 3, "questions": 4, "groups": 2, "plans": 4, "batches": 8, "rejections": 2,
             "reasons": 3}
CORE_SCALARS = ("profile", "card_profile", "archive_id", "snapshot_id", "ledger_revision", "ledger_sha256",
                "context_efficiency_profile", "output_profile", "reference_profile", "parent_history_coverage", "lineage_return_summaries",
                "summary_ref", "subject_watermark", "capability_snapshot_sha256", "method_cards_sha256",
                "dispatch_slots", "idle_worker_gpus", "standby_requested", "capacity_until_next_decision", "current_time_unix", "allocation_remaining_wall_s", "review_scope", "active_work",
                "decision_instruction", "goal", "success_hierarchy",
                "previous_rejections_coverage", "source_presentation_sha256", "context_sha256", "qualification_task", "llm_budget")
# Keys the core reduces or replaces; any other task_context key is copied unchanged
# (unknown content is mandatory by default and can force a typed overflow, never vanish).
CORE_HANDLED = frozenset({*CORE_SCALARS, "target", "reviewed_priors", "methods", "capabilities", "method_cards",
    "observation_protocols", "action_schema", "supply_signals", "decision_focus",
    "parent_supply", "evaluation_state", "leases", "subjects", "input_rows", "input_row_coverage",
    "decision_episode_memory", "active_question_memory", "active_question_coverage", "paired_proton_groups",
    "proton_plans", "previous_rejections", "detail_refs", "presentation", "presentation_sha256",
    "advisory_observations", "geometry_reviews", "ph_tau", "utilization", "shared_native_parameters"})


# Structural campaigns: the packed core is bounded independently of receipt-note size and
# count and of archive growth. Each executable method carries a fixed-size ``receipt_notes``
# summary and ``omitted_parameter_defaults`` as initial values, retaining {initial, meaning}
# where parameter semantics are supplied. The full receipt
# notes and default table are the ``capability_notes`` static snapshot row. Growing ID lists
# (barrier, open rounds, center plans, canaries) show at most MODERN_CORE_CAPS["ids"] members
# plus their total; the ledger summary (summary_ref field evaluation_state), the subject
# watermark row and the proton_plans index row hold every member.
MODERN_CORE_CAPS = {"note_chars": 90, "limitation_chars": 80, "ids": 4, "text_chars": 240, "bottlenecks": 6,
                 "ph_p1_limitations": 2, "ph_p1_chars": 120, "nested_bytes": 400}
# Barrier members shown by ID (open rounds: per-launch evaluation progress); every other barrier list
# (obligation/observation IDs: controller-only subjects) is shown as its count.
ADDRESSABLE_BARRIER_LISTS = frozenset({"open_round_ids"})


def _clip(value, limit):
    """Explicitly marked core narrative bound: ``…[+N]`` (N characters omitted)."""
    if not isinstance(value, str) or len(value) <= limit:
        return value
    return value[:limit] + f"…[+{len(value) - limit}]"


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _capped_list(values, limit):
    values = list(values or [])
    return values[:limit], len(values)


def core_receipt_notes(cap, *, limitations=True):
    """Fixed-size per-method form of the receipt notes (runtime_evidence, limitations).

    At most one runtime summary (note_chars), the measured worker GPU-h range and (Planner)
    the first limitation (limitation_chars) with the limitation count, whatever the size or
    number of the receipt's notes."""
    out = {}
    evidence = cap.get("runtime_evidence")
    if evidence is not None:
        observations = [o for o in (evidence.get("observations") or []) if isinstance(o, dict)]\
            if isinstance(evidence, dict) else []
        summary = evidence.get("summary") if isinstance(evidence, dict) else evidence
        out["runtime"] = _clip(summary if isinstance(summary, str) else json_bytes(summary),
                               MODERN_CORE_CAPS["note_chars"])
        hours = [o["worker_gpu_h"] for o in observations if _number(o.get("worker_gpu_h"))]
        if hours:
            out["worker_gpu_h_range"] = [min(hours), max(hours)]
    limitations = cap.get("limitations") if limitations else None
    if isinstance(limitations, list) and limitations:
        first = limitations[0]
        out["limitation"] = _clip(first if isinstance(first, str) else json_bytes(first),
                                  MODERN_CORE_CAPS["limitation_chars"])
        out["limitations_total"] = len(limitations)
    return out or None


def _core_native_parameters(params):
    """Native domains stay exact; only a growing enum (Proton center_plan_id) is capped, with its total."""
    if not isinstance(params, dict):
        return params
    out = {}
    for name, domain in params.items():
        enum = domain.get("enum") if isinstance(domain, dict) else None
        if name == "center_plan_id" and isinstance(enum, list) and len(enum) > MODERN_CORE_CAPS["ids"]:
            domain = {**domain, "enum": enum[-MODERN_CORE_CAPS["ids"]:], "enum_total": len(enum),
                      "enum_complete": "task_context.presentation.context_indexes.proton_plans names the full archived list"}
        out[name] = domain
    return out


def compact_parameter_defaults(defaults, *, meanings_only=False):
    """Keep parameter semantics when compacting values; no change to native defaults."""
    out = {}
    for name, value in defaults.items():
        if isinstance(value, dict) and value.get("meaning"):
            out[name] = {"initial": value.get("initial"), "meaning": value["meaning"]}
        elif not meanings_only:
            out[name] = value.get("initial") if isinstance(value, dict) else value
    return out


def _core_capability(cap, supervisor, modern=False):
    if not isinstance(cap, dict):
        return cap
    if not cap.get("executable"):
        return {"executable": False, "qualification_status": cap.get("qualification_status"),
                "unavailable_reason": bounded_text(cap.get("unavailable_reason"), 160),
                **({"parent_criteria": cap["parent_criteria"]} if "parent_criteria" in cap else {})}
    if modern:
        out = {k: cap[k] for k in ("executable", "requires_parent_pdb", "resource_class",
            "solver_profile_id", "desired_direction", "native_setup", "output_bound_semantics", "parent_criteria") if k in cap}
        if not supervisor:
            if "native_parameters" in cap:
                out["native_parameters"] = _core_native_parameters(cap["native_parameters"])
        defaults = cap.get("omitted_parameter_defaults")
        if isinstance(defaults, dict):
            compact = compact_parameter_defaults(defaults, meanings_only=supervisor)
            if compact:
                out["omitted_parameter_defaults"] = compact
        # Supervisor: runtime for lease sizing; Planner: runtime plus the first limitation.
        notes = core_receipt_notes(cap, limitations=not supervisor)
        if notes:
            out["receipt_notes"] = notes
        if isinstance(cap.get("refinement_cost_model"), dict):  # Fixed-size, both roles
            out["refinement_cost_model"] = cap["refinement_cost_model"]
        return out
    # Measured runtime evidence and receipt limitations inform lease sizing (Supervisor) and
    # method choice (Planner).
    keys = (("executable", "requires_parent_pdb", "resource_class", "runtime_evidence", "limitations",
             "solver_profile_id", "desired_direction", "native_setup", "output_bound_semantics", "parent_criteria") if supervisor else
            ("executable", "requires_parent_pdb", "resource_class", "native_parameters", "omitted_parameter_defaults",
             "runtime_evidence", "limitations", "solver_profile_id", "desired_direction", "native_setup",
             "output_bound_semantics", "parent_criteria"))
    return {k: cap[k] for k in keys if k in cap}



def _core_method(entry, supervisor, modern):
    from .method_view import description_fields
    if not isinstance(entry, dict):
        return entry
    out = {**description_fields(entry), **_core_capability(entry, supervisor, modern)}
    if supervisor and "native_parameters" not in out:
        parameters = entry.get("native_parameters")
        descriptions = {
            name: {"description": rule["description"]}
            for name, rule in (parameters.items() if isinstance(parameters, dict) else ())
            if isinstance(rule, dict) and isinstance(rule.get("description"), str)}
        if descriptions:
            out["native_parameters"] = descriptions
    return out


def _factor_shared_domains(capabilities, prefix="complexa_"):
    """Lossless (structural Planner core): native domains identical across the executable ``prefix``
    variants are listed once in ``shared_native_parameters``; each variant names the share."""
    family_caps = {f: c for f, c in capabilities.items() if f.startswith(prefix) and isinstance(c, dict)
                   and isinstance(c.get("native_parameters"), dict)}
    if len(family_caps) < 2:
        return None
    first, *rest = family_caps.values()
    shared = {name: domain for name, domain in first["native_parameters"].items()
              if all(other["native_parameters"].get(name) == domain for other in rest)}
    if not shared:
        return None
    key = prefix.rstrip("_")
    for cap in family_caps.values():
        cap["native_parameters"] = {n: d for n, d in cap["native_parameters"].items() if n not in shared}
        cap["shared_native_parameters"] = key
    return {key: shared}


def _flat_measured(value):
    """Structural core: {status: measured, value: v} -> v (other qualifiers kept); unknown stays explicit."""
    if isinstance(value, dict):
        if value.get("status") == "measured" and "value" in value:
            rest = {k: v for k, v in value.items() if k not in {"status", "value"}}
            return _flat_measured(value["value"]) if not rest else {"value": _flat_measured(value["value"]), **rest}
        return {k: _flat_measured(v) for k, v in value.items()}
    return value


def _core_mapping(value):
    """A bounded nested value of a growing ledger mapping/list: kept when small, else counted."""
    if isinstance(value, list):
        shown, total = _capped_list(value, MODERN_CORE_CAPS["ids"])
        return shown, (total if total > len(shown) else None)
    if isinstance(value, dict) and len(json_bytes(value)) > MODERN_CORE_CAPS["nested_bytes"]:
        return {"omitted_by_packing": True, "members": len(value), "sha256": digest(value)}, None
    return value, None


def _core_barrier(barrier):
    if not isinstance(barrier, dict):
        return barrier
    out = {}
    for key, value in barrier.items():
        if isinstance(value, list) and key not in ADDRESSABLE_BARRIER_LISTS:
            out[key.removesuffix("_ids") + "_count"] = len(value)
            continue
        out[key], total = _core_mapping(value)
        if total is not None:
            out[key + "_total"] = total
    return out


def _core_evaluator(evaluator):
    if not isinstance(evaluator, dict) or not isinstance(evaluator.get("canaries"), dict):
        return evaluator
    canaries = evaluator["canaries"]
    latest = canaries[list(canaries)[-1]] if canaries else None
    return {**{k: v for k, v in evaluator.items() if k != "canaries"}, "canaries_total": len(canaries),
            "latest_canary_status": latest.get("status") if isinstance(latest, dict) else None}


def core_ph_p1_qualification(value):
    """Compact PH-P1 scope/control receipt state (status, control pass counts, first limitations)."""
    if not isinstance(value, dict):
        return value
    limitations = value.get("limitations") or []
    out = {k: value.get(k) for k in ("status", "positive_controls", "positive_controls_PH_P1_numeric_pass")
           if k in value}
    out["limitations"] = [_clip(x, MODERN_CORE_CAPS["ph_p1_chars"]) for x in limitations[:MODERN_CORE_CAPS["ph_p1_limitations"]]]
    out["limitations_total"] = len(limitations)
    return out


#: How many short launches the packed core names before it falls back to
#: the count alone. Constant, so the core still does not grow with the archive.
CORE_BELOW_OBLIGATION_IDS = 8


def core_evidence_readiness(value, config=None):
    """Compact `decision_focus.evidence_readiness` for the packed core.

    The packed core is entered when the full view does not fit, which is
    exactly when the system prompt's summary of the evaluation obligation matters most.
    A bounded form is kept: the three counts, the ids of the launches still below
    their obligation (capped, with the total beside them), and one rule sentence that
    states the per-launch scope and that running launches never hold planning.
    """
    if not isinstance(value, dict):
        return value
    short = value.get("below_obligation_batch_ids") or []
    out = {k: value.get(k) for k in ("launches_ready", "launches_awaiting_evidence",
                                     "launches_all_claimed_by_other_launches",
                                     "launches_below_obligation") if k in value}
    out["below_obligation_batch_ids"] = list(short[:CORE_BELOW_OBLIGATION_IDS])
    if len(short) > CORE_BELOW_OBLIGATION_IDS:
        out["below_obligation_batch_ids_total"] = len(short)
    from .execution.tranches import evaluation_tranche_size
    size = evaluation_tranche_size(config)
    out["rule"] = (f"Per launch: round sealed and min({size}, that launch's unique finals) canonical L "
                   "admitted and settled; required_canonical_evaluations/admitted_canonical_evaluations per batch are the "
                   "terms. A free worker is a planning trigger; launches running elsewhere never hold "
                   "planning. Evidence-quality standard, not a wait condition.")
    return out


def _core_items(collection):
    if isinstance(collection, dict):
        return collection.get("items"), collection
    return collection, {}


def core_view(view, *, supervisor):
    """Whitelisted minimal task_context built from a prompt view (never from raw rows)."""
    view = deepcopy(view)
    from .context_profiles import efficient, retain_memory
    from .target_context_view import normalize_context
    from .method_view import merge_method_view
    view = normalize_context(merge_method_view(view))
    from .campaign_objective import goal_for_prompt
    if "goal" in view:
        view["goal"] = goal_for_prompt(view["goal"])
    from .prior_claims import normalize_prior_claims
    if "reviewed_priors" in view:
        view["reviewed_priors"] = normalize_prior_claims(view["reviewed_priors"],
            goal_ids=[goal["id"] for goal in (view.get("goal") or {}).get("secondary_goals", [])])
    modern = modern_reasoning(view.get("profile"))
    out = {k: view[k] for k in CORE_SCALARS if k in view}
    statics = (view.get("presentation") or {}).get("static_context_refs") or {}
    indexes = (view.get("presentation") or {}).get("context_indexes") or {}
    target = view.get("target")
    if isinstance(target, dict):
        out["target"] = copy.deepcopy(target)
        mapping = out["target"].pop("residue_mapping", None)
        if mapping is not None:
            out["target"]["residue_mapping_count"] = len(mapping)
            out["target"]["mapping_detail_omitted"] = True
    priors = view.get("reviewed_priors")
    if isinstance(priors, dict) and priors.get("in_system_prompt"):
        out["reviewed_priors"] = priors  # Structural: already the stub of the system-prompt STATIC CONTEXT member
    elif isinstance(priors, dict):
        from .target_context import direct_prior_view
        out["reviewed_priors"] = {**direct_prior_view(priors),
                                  "detail_ref": statics.get("reviewed_priors")}
    out["methods"] = {family: _core_method(entry, supervisor, modern)
                      for family, entry in (view.get("methods") or {}).items()}
    if modern and not supervisor:
        shared = _factor_shared_domains(out["methods"])
        if shared:
            out["shared_native_parameters"] = {
                **shared, "meaning": "native parameter domains of every method naming this share, in addition "
                                     "to its own native_parameters (identical domains listed once)"}
    out["observation_protocols"] = {pid: {k: p[k] for k in (
        "protocol_id", "kind", "executable", "input_forms", "qualified",
        "observation_card", "reason", "detail", "unavailable_reason") if k in p}
        for pid, p in (view.get("observation_protocols") or {}).items()}
    if supervisor and "action_schema" in view:
        # Prose duplicated by the Supervisor system rules is dropped; every field/enum stays.
        out["action_schema"] = {k: v for k, v in view["action_schema"].items() if k not in {
            "initial_canonical_evaluation_reservation", "rejections", "budget", "request_id", "reason_ref_source"}}
    signals = view.get("supply_signals")
    if isinstance(signals, dict):
        near = signals.get("near_miss") or {}
        out["supply_signals"] = {**({"ph": signals["ph"]} if "ph" in signals else {}),
            "roots": {k: v for k, v in (signals.get("roots") or {}).items() if k != "scope"},
            "near_miss": {"n_near_miss_canonical_evaluations": near.get("n_near_miss_canonical_evaluations"),
                          "axes": {axis: {k: v.get(k) for k in ("n_failing", "min_gap_to_boundary")}
                                   for axis, v in (near.get("axes") or {}).items()}},
            "meaning": "unknown is never zero; not SU credit or an experimental outcome"}
        if modern:
            out["supply_signals"] = _flat_measured(out["supply_signals"])
            out["supply_signals"]["meaning"] = ("plain numbers are measured values; unknown stays {status: unknown}; "
                                                "unknown is never zero; not SU credit or an experimental outcome")
    focus = view.get("decision_focus")
    if isinstance(focus, dict):
        changes = focus.get("changes") or {}
        bottlenecks = focus.get("bottlenecks")
        if modern and isinstance(bottlenecks, list):
            bottlenecks = [_clip(b, MODERN_CORE_CAPS["text_chars"]) for b in bottlenecks[:MODERN_CORE_CAPS["bottlenecks"]]]
        out["decision_focus"] = {"bottlenecks": bottlenecks, "resources": focus.get("resources"),
            "changes": {k: changes.get(k) for k in ("added_count", "changed_count")},
            "affordable_options": {k: (focus.get("affordable_options") or {}).get(k) for k in (
                "qualified_families", "canonical_evaluation_reservation_per_unique_sequence_gpu_h",
                "canonical_evaluation_initial_batch_reservation_gpu_h", "resource_increment_gpu_h_scope")}}
        # Present only where Complexa launches are judged by their own AF2 check (no L reservation).
        out["decision_focus"]["affordable_options"].update(
            {k: v for k, v in (focus.get("affordable_options") or {}).items()
             if k in ("complexa_inline_evaluation_reservation_gpu_h", "complexa_inline_evaluation")})
        # The per-launch evidence rule must survive the core. Constant size: three counts, the capped ids of the launches
        # still short, and one rule line.
        readiness = focus.get("evidence_readiness")
        if isinstance(readiness, dict):
            out["decision_focus"]["evidence_readiness"] = core_evidence_readiness(readiness, view.get("evaluation_state"))
    supply = view.get("parent_supply")
    if isinstance(supply, dict):
        out["parent_supply"] = {k: supply.get(k) for k in (
            "status", "lane_status", "lane_capability", "admission_counts", "admission_detail_ref",
            "registered_admissible_parent_count", "status_bearing_supply") if k in supply}
        if "lane_reasons" in supply:
            out["parent_supply"]["lane_reasons"] = [bounded_text(r, 160) for r in supply["lane_reasons"][:CORE_CAPS["reasons"]]]
        budget = supply.get("pilot_budget")
        if isinstance(budget, dict):
            out["parent_supply"]["pilot_budget"] = {k: budget.get(k) for k in ("status", "pilot_status", "reason")}
            if modern:
                out["parent_supply"]["pilot_budget"]["reason"] = _clip(budget.get("reason"), MODERN_CORE_CAPS["text_chars"])
        if modern and "ph_p1_qualification" in supply:
            out["parent_supply"]["ph_p1_qualification"] = core_ph_p1_qualification(supply["ph_p1_qualification"])
    tranches = view.get("evaluation_state")
    if isinstance(tranches, dict):
        batches = (tranches.get("batches") or {})
        items = batches.get("items") or {}
        # The per-launch obligation terms stay in the core beside the counts,
        # so "required vs admitted" is readable per batch and not only campaign-wide.
        core_keys = ("dispatch_state", "unique_sequences", "valid_canonical_evaluation_complete", "incomplete", "unselected_tail",
                     "obligation_closed", "evidence_ready", "evidence_status", "required_canonical_evaluations",
                     "admitted_canonical_evaluations")
        open_items = {b: {k: s[k] for k in core_keys if k in s} for b, s in items.items()
                      if s.get("form") != "closed_batch_counts"}
        kept = dict(list(open_items.items())[-CORE_CAPS["batches"]:])
        leases = (view.get("leases") or {}).get("items") or {}
        for bid, counts in kept.items():  # lease fields merged into the open batch entry
            if modern and not supervisor:
                continue  # Structural Planner core: cards never act on leases (Supervisor core keeps them)
            counts.update({f"lease_{k}": v for k, v in (leases.get(bid) or {}).items()
                           if k != "dispatch_state" and not (modern and k == "lease_revision")})
        out["evaluation_state"] = {k: tranches.get(k) for k in (
            "evaluation_tranche_size", "evaluation_tail_policy", "barrier", "spent_gpu_h", "reserved_gpu_h", "total_gpu_h", "ph_limits", "ph_spent_plus_committed",
            "evaluator") if k in tranches}
        if modern:
            if "barrier" in out["evaluation_state"]:
                out["evaluation_state"]["barrier"] = _core_barrier(tranches["barrier"])
            if "evaluator" in out["evaluation_state"]:
                out["evaluation_state"]["evaluator"] = _core_evaluator(tranches["evaluator"])
        out["evaluation_state"]["batches"] = {"items": kept, "shown": len(kept), "total": batches.get("total"),
                                                 "form": "open_batch_counts_with_lease"}
        subjects = view.get("subjects") or {}
        local = lambda refs, wanted=None: [r.get("local_id") for r in (refs or [])
                                           if wanted is None or r.get("local_id") in wanted]
        out["subjects"] = {"archive_id": view.get("archive_id"),
            **({"campaign": subjects["campaign"].get("local_id")} if subjects.get("campaign") else {}),
            "batches": local(_core_items(subjects.get("batches"))[0], kept),
            # Pending standby launches a control review may stop (kind=candidate).
            **({"standby_launches": local(subjects["standby_launches"])} if subjects.get("standby_launches") else {}),
            "form": "local IDs; a subject_ref is {archive_id, kind: "
                    + ("campaign|" if subjects.get("campaign") else "") + "batch|candidate, local_id}"}
    rows = view.get("input_rows") or []
    # The core budget never removes an active_question_dependency row, and the
    # coverage counters state what actually survived.
    survivors = protected_rows_first(rows, CORE_CAPS["rows"])
    out["input_rows"] = [{k: v for k, v in (row if row.get("stub") else row_stub(row)).items() if k != "citation_key"}
                         for row in survivors]
    if kept := batch_conditions(out["input_rows"], view.get(BATCH_CONDITIONS) or {}):
        out[BATCH_CONDITIONS] = kept
    coverage = view.get("input_row_coverage") or {}
    if "lineage_return_summaries" in out:
        shared = out["lineage_return_summaries"]
        refs = {digest(r["lineage_return_ref"]) for r in out["input_rows"] if r.get("lineage_return_ref")}
        out["lineage_return_summaries"] = {**shared, "items": {
            key: value for key, value in shared["items"].items() if digest(value["detail_ref"]) in refs}}
    out["input_row_coverage"] = {"shown": len(out["input_rows"]), "total": coverage.get("total"),
                                 **recount_protected(coverage, rows, survivors),
                                 "index_ref": indexes.get("input_rows"), "stub_form": True,
                                 "citation_key": "JSON array string [archive_id, kind, local_id] of a row ref",
                                 **({"priority": coverage["priority"]} if "priority" in coverage else {})}
    episodes, meta = _core_items(view.get("decision_episode_memory"))
    rank = {"unresolved_episode": 0, "latest_route_operational_failure": 1}
    episodes = sorted(episodes or [], key=lambda e: min([rank.get(r, 2) for r in e.get("retention_reasons", [])] or [2]))
    out["decision_episode_memory"] = {"items": [e if e.get("stub") else episode_stub(e)
                                                for e in episodes[:CORE_CAPS["episodes"]]],
                                      "total": meta.get("total"), "index_ref": indexes.get("decision_episodes")}
    questions = sorted(view.get("active_question_memory") or [],
                       key=lambda q: q.get("retention_reason") != "pending_execution")
    out["active_question_memory"] = [q if q.get("stub") else question_stub(q)
                                     for q in questions[:CORE_CAPS["questions"]]]
    if efficient(view):
        out["decision_episode_memory"]["items"] = retain_memory(
            episodes, CORE_CAPS["episodes"], "episode", stub=episode_stub)
        out["active_question_memory"] = retain_memory(
            questions, CORE_CAPS["questions"], "question", stub=question_stub)
    out["active_question_coverage"] = {"total": (view.get("active_question_coverage") or {}).get("total"),
                                       "index_ref": indexes.get("active_questions"), "meaning": QUESTION_OUTCOME_MEANING}
    if "paired_proton_groups" in view:
        groups, meta = _core_items(view["paired_proton_groups"])
        out["paired_proton_groups"] = {"items": [g if g.get("stub") else group_stub(g)
                                                 for g in (groups or [])[-CORE_CAPS["groups"]:]],
                                       "total": meta.get("total"), "index_ref": indexes.get("paired_proton_groups"),
                                       "selective_energy_sign_rule": {d: SHORT_SIGN_RULES.get(d) for d in
                                           (meta.get("selective_energy_sign_rule") or {})}}
    if "proton_plans" in view:
        plans, meta = _core_items(view["proton_plans"])
        # Structural: a core plan keeps its parent_ref (the execution parent a Proton card must name)
        # and the index row lists every available plan with its parent_ref.
        plan_keys = (("center_plan_id", "parent_ref", "family", "stage", "reservation_status") if modern
                     else ("center_plan_id", "family", "stage", "reservation_status"))
        out["proton_plans"] = {"items": [{k: p.get(k) for k in plan_keys}
                                         for p in (plans or [])[-CORE_CAPS["plans"]:]],
                               "total": meta.get("total"),
                               "center_tokens": "derived from the frozen solver profile per family; see method card"}
        if modern:
            out["proton_plans"]["index_ref"] = indexes.get("proton_plans")
    rejections = view.get("previous_rejections") or []
    out["previous_rejections"] = [{"detail_ref": r.get("detail_ref"), "code": r.get("code"),
                                   "reason": bounded_text(r.get("reason"), 120), "decision_id": r.get("decision_id")}
                                  for r in rejections[:CORE_CAPS["rejections"]] if isinstance(r, dict)]
    out["detail_refs"] = [view["summary_ref"]] if view.get("summary_ref") else []
    advisory = view.get("advisory_observations")
    if isinstance(advisory, dict):
        out["advisory_observations"] = {**{k: v for k, v in advisory.items() if not isinstance(v, (list, dict))},
                                        "items": (advisory.get("items") or [])[:2]}
        if 'automatic_policy' in advisory:
            out['advisory_observations']['automatic_policy'] = advisory['automatic_policy']
    reviews = view.get("geometry_reviews")
    if isinstance(reviews, dict):
        out["geometry_reviews"] = {k: v for k, v in reviews.items() if not isinstance(v, (list, dict))}
    tau = view.get("ph_tau")
    if isinstance(tau, dict):
        # Counts/status only (no per-group list); values are never present anyway.
        results = tau.get("lambda_positive_results") or {}
        calibration = tau.get("calibration")
        out["ph_tau"] = {**{k: tau.get(k) for k in ("schema", "blinding_status", "policy_source",
                                                    "latest_calibration_receipt", "freeze", "tau_status",
                                                    "operator_action")},
                         "lambda_positive_results": {"totals": results.get("totals"),
                                                     "values_withheld": results.get("values_withheld"),
                                                     "groups": len(results.get("groups") or [])},
                         "calibration": ({k: v for k, v in calibration.items() if not isinstance(v, (list, dict))}
                                         if isinstance(calibration, dict) else calibration)}
    utilization = view.get("utilization")
    if isinstance(utilization, dict):
        out["utilization"] = utilization  # fixed keys (one per idle cause); no per-interval rows
    for key, value in view.items():
        if key not in CORE_HANDLED:
            out[key] = value
    presentation = view.get("presentation") or {}
    out["presentation"] = {"profile": PROFILE, "form": "packed_core",
                           "full_context_sha256": presentation.get("full_context_sha256"),
                           "context_indexes": indexes, "static_context_refs": statics,
                           "meaning": ("Packed core of the same snapshot: stubs, counts and exact refs only. "
                                       "Omitted members keep their exact refs; omitted is not "
                                       "negative evidence.")}
    if modern:
        out["presentation"]["meaning"] = (
            "Packed core of the same snapshot; omitted is not negative evidence. receipt_notes: fixed-size; "
            "omitted_parameter_defaults: parameter -> initial value or {initial, meaning} "
            "(full: static_context_refs.capability_notes). "
            "'…[+N]': N chars omitted; *_total/*_count: capped lists (full: summary_ref field evaluation_state, "
            "subject_watermark.ref, context_indexes).")
    return deepcopy(out)


def json_bytes(value) -> str:
    import json
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
