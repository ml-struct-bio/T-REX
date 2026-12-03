"""Declarative retention policy: which key the model keeps, in what form, and why.

Without a declared table, the packed request would be whatever a fixed list of
reduction functions happened to leave behind once the body fit under the byte ceiling:
reviewable only by reading every step implementation, and silently permissive -- an
unknown ``task_context`` member copied into the "core" unchanged could push the request
to the ceiling with nobody declaring that it belonged there.

The table below is the single source of truth. Every key path that can appear in a
Planner or Supervisor request body carries one row:

``KEEP``
    Always transmitted whole, at every tier. Identities, frozen hashes, exact refs,
    numbers, the action contract and everything the candidate validator or the Proton
    blinding (``trex.proton.blinding``) depends on. A ``KEEP`` row is never reduced, so it is also the set of
    members that can legitimately force a typed ``context_ceiling`` failure.

    ``KEEP`` has two kinds, because conflating them would let the last
    packing step destroy evidence. **Literal preservation** is the default: the value is
    transmitted as it is, and no step may hash-stub, truncate or delete it.
    **Recomputed receipt** (``recomputed=True``) covers the handful of rows whose value
    describes the presentation itself -- the presentation hashes and the shown/total
    coverage counters. Those fields must always be present, and must be restated for what
    actually went out, which is the opposite of leaving them untouched. No ``KEEP`` row of
    either kind may be removed.
``COMPACT``
    Transmitted in the declared compact form once its tier is reached. ``stages``
    names every form the member can take, in order, with the step that produces it.
``DROP``
    Removed once its tier is reached. ``recover`` names the ref through which the
    model can still fetch it, so nothing is silently forgotten.

``stages`` entries are ``(tier, form, step)``. ``context_packing.pack`` derives its
reduction order straight from this table (``ordered_steps``), applies tier after tier
and transmits as soon as the request fits -- so a low tier means "give this up first"
and the tiers are an explicit editorial decision, not a byte-pressure artefact.

After this selection, opt-in shared_evidence may share identical surviving
description text through a direct description_text_ref. This is a
lossless text representation, not an additional dropping tier: the literal source
and each record's identity/status/reference_origin stay in the same input. Raw
dependency evidence rows are excluded; sharing never increases the request size.
The same final-view pass may move exact bins present on every surviving row into
the existing input_row_coverage.common_bins. Its explicit scope excludes index
and dependency evidence rows; differing/missing values remain inline. No packing tier or
evidence selection changes, and the final request must become smaller.

``LAST_RESORT`` holds two steps outside the table for the case where the
fully table-compacted core still does not fit; after them ``pack`` raises the typed
ceiling error rather than inventing a reduction.

A key with no row is **not** silently stubbed: ``unclassified()`` reports it,
``pack`` records it in ``context_packing.unclassified_paths``, and
``test_retention_policy.py`` fails the build.

``declared_retention_policy`` (structural profile; these steps are no-ops under
``target_frame_campaign``): ``static_compact`` (tier 19) reduces the system-prompt STATIC
CONTEXT block before any per-design row is reduced; ``priority_rows_8``/``priority_rows_0``
(tiers 20/21) keep rows in the ``trex.llm.row_priority`` order and demote rows to exact
``input_row_index`` entries;
``row_index_16`` (tier 41) shortens that index from its lowest-priority tail.
"""
from __future__ import annotations

from dataclasses import dataclass

KEEP = "keep"
COMPACT = "compact"
DROP = "drop"
PROFILE = "declared_retention_policy"
BOTH = ("planner", "supervisor")


@dataclass(frozen=True)
class Rule:
    """One declared decision about one key path."""

    path: str
    disposition: str
    reason: str
    #: ``(tier, form, step)``; empty for KEEP.
    stages: tuple = ()
    #: Does the source member grow with archive size (results/decisions/ticks)?
    grows: bool = False
    #: Where an omitted member stays reachable.
    recover: str | None = None
    roles: tuple = BOTH
    notes: str = ""
    #: A KEEP row whose VALUE is a presentation receipt (a hash or a shown/total
    #: counter) rather than decision content. Packing must keep the field and RESTATE it
    #: for what was actually transmitted; it must never hash-stub or delete it. Literal
    #: preservation ("transmitted byte-for-byte") applies to every other KEEP row.
    recomputed: bool = False

    def tiers(self) -> tuple:
        return tuple(tier for tier, _, _ in self.stages)

    def steps(self) -> tuple:
        return tuple(step for _, _, step in self.stages)


def _keep(path, reason, *, roles=BOTH, grows=False, notes="", recomputed=False):
    return Rule(path=path, disposition=KEEP, reason=reason, roles=roles, grows=grows, notes=notes,
                recomputed=recomputed)


def _compact(path, reason, stages, *, grows=False, recover=None, roles=BOTH, notes=""):
    return Rule(path=path, disposition=COMPACT, reason=reason, stages=tuple(stages), grows=grows,
                recover=recover, roles=roles, notes=notes)


def _drop(path, reason, stages, *, grows=False, recover=None, roles=BOTH, notes=""):
    return Rule(path=path, disposition=DROP, reason=reason, stages=tuple(stages), grows=grows,
                recover=recover, roles=roles, notes=notes)


# ---------------------------------------------------------------------------
# The table. Tier numbers are the packing order; see ``ordered_steps``.
# ---------------------------------------------------------------------------

POLICY = (
    _keep("planner_assessment", "Planner interpretation and exact call/input provenance; retain beside raw evidence in every tier.", roles=("supervisor",)),
    _keep("decision_shared", "Exact values referenced by shown execution examples and candidate histories; alias targets stay in every packing tier."),
    # ---- request body -----------------------------------------------------
    _compact("task_context", "The decision state itself; the core is a whitelist of stubs, counts and exact refs.",
             [(42, "packed_core (decision_context.core_view)", "core_task_context"),
              (44, "packed_core_minimum: one stub per collection", "core_minimum"),
              (45, "packed_core_emergency: action contract only, everything else a hash stub", "core_emergency")],
             grows=True, recover="summary_ref, context_indexes, static_context_refs, detail_refs"),
    _compact("evidence", "Run-level measured signals. The core keeps progress, route returns and execution evidence; the full "
                         "EvidenceSummary is one snapshot row.",
             [(38, "progress + route/execution evidence + full_summary_ref", "core_evidence")],
             grows=True, recover="evidence.presentation.full_summary_ref"),
    _compact("hypotheses", "This tick's cards: the Supervisor must read the intent contract to rank them.",
             [(25, "stubs: current description and method/config/parent proposals whole; "
                   "exact source evidence_refs and requested observations retained; ancillary fields omitted", "hypotheses"),
              (40, "core: id, intent, proposals with comparison refs, requested observations; current description "
                   "whole; exact source evidence_refs retained; requested observation conditions whole",
               "core_hypotheses")],
             recover="task_context.context_indexes.active_questions",
             notes="the emergency step keeps the core form (EMERGENCY_KEEP_MEMBERS); if it cannot fit, the "
                   "call fails as context_ceiling"),
    _compact("candidates", "The ranked action set; identity, parameters and intent contract are validator inputs.",
             [(32, "compact: current exact hypothesis refs and source evidence remain on hypotheses", "candidates"),
              (39, "core: identity, config_delta, parent/comparison refs and supplied baseline", "core_candidates")],
             roles=("supervisor",), recover="task_context.context_indexes.active_questions"),
    _compact("active_hypotheses", "Recent cards and unfinished work from earlier ticks; current descriptions and method/config/parent proposals retain the research direction.",
             [(4, "bounded stub view (decision_context.active_hypothesis_view)", "active_hypothesis_stubs"),
              (26, "newest 8 stubs", "active_hypotheses_8"),
              (37, "newest 4 stubs", "active_hypotheses_4"),
              (43, "newest 2 stubs", "active_hypotheses_2")],
             grows=True, roles=("planner",), recover="task_context.context_indexes.active_questions"),
    _drop("cross_campaign_memory", "Historical advisory prior from other campaigns; never evidence about this one.",
          [(2, "contextual_design_memory replaced by its sha256", "memory_contextual"),
           (13, "whole prior replaced by source + presentation_contract", "memory_whole")],
          recover="cross_campaign_memory.source"),
    # A Supervisor body carries this on every tick with an observation-only card.
    # It is the exact `evaluate_more` form of this tick's cards' input refs:
    # bounded by the cards in hand, not by the archive, and part of what the Supervisor must
    # read to validate an observation action -- so KEEP, like the action contract itself.
    _keep("observation_proposals", "The evaluate_more subject_ref and observation_requests of this tick's "
                                   "observation-only cards (request_id, kind, protocol_id, input_ref, subject "
                                   "batch) plus the `completion` note that they are not complete actions. "
                                   "Presentation for the Supervisor, never authority: only a validated action "
                                   "admits observations.",
          roles=("supervisor",)),
    _keep("observation_inputs", "Exact admitted input refs for the advisory candidates under review; "
                               "missing or mismatched ledger evidence is explicitly unavailable. "
                               "Presentation only, without dispatch or scientific authority.",
          roles=("supervisor",)),
    _keep("context_packing", "The transmitted reduction receipt; the model must know what was reduced."),
    Rule("diagnostics", DROP,
         "Derived navigation regenerated at each tier; omitted before source reduction when it does not "
         "fit. This per-tier budget check is recorded in layout.diagnostic_navigation.",
         recover="existing evidence and task_context source fields; diagnostic_view.SOURCES",
         recomputed=True),
    _keep("context_dependency_evidence", "Bounded contract components from the frozen context; a new role decision is required."),
    _keep("task_context.reference_profile", "Optional independently versioned reference transport."),
    _keep("available_families_this_cluster", "Executable families on this cluster; an action naming any other "
                                             "family is rejected.", roles=("planner",)),
    _keep("question", "The role instruction of a fixed qualification probe."),

    # ---- task_context: identity, provenance, action contract (never reduced)
    _keep("task_context.profile", "Goal profile; selects the rule set the model must follow."),
    _keep("task_context.card_profile", "Campaign-owned card contract; not a repeated per-card model field."),
    _keep("task_context.context_efficiency_profile", "Versioned presentation profile; independent rollback of compression."),
    _keep("task_context.output_profile", "Versioned wire output and deterministic display-field adaptation contract."),
    _keep("task_context.lineage_return_summaries", "Shared returns of displayed roots; original receipts remain queryable."),
    _keep("task_context.goal_table_legend", "Exact goal table decoding; no source facts inferred."),
    _keep("task_context.goal_detail_selection", "Representative-detail counts and missingness scope; not an execution policy."),
    _keep("task_context.parent_history_coverage", "Scope and completeness of execution history; absence is not never tried."),
    _keep("task_context.archive_id", "Archive identity; every subject_ref and citation carries it."),
    _keep("task_context.snapshot_id", "Binds every decision to this frozen snapshot."),
    _keep("task_context.ledger_revision", "Ledger revision the decision is taken against."),
    _keep("task_context.ledger_sha256", "Frozen ledger hash."),
    _keep("task_context.context_sha256", "Frozen context hash."),
    _keep("task_context.presentation_sha256", "Hash of the presentation actually transmitted.", recomputed=True),
    _keep("task_context.source_presentation_sha256", "Hash of the presentation this one was reduced from.", recomputed=True),
    _keep("task_context.capability_snapshot_sha256", "Binds the capability set the action is validated against."),
    _keep("task_context.method_cards_sha256", "Binds the packaged method cards."),
    _keep("task_context.summary_ref", "The frozen EvidenceSummary row; the recovery path for everything omitted."),
    _keep("task_context.subject_watermark", "Ledger row listing every subject; recovers capped subject lists."),
    _keep("task_context.goal", "Campaign objective."),
    _keep("task_context.success_hierarchy", "Ranking rule; the model cannot choose correctly without it."),
    _keep("task_context.resolved_evaluation_policy", "Exact frozen evaluation criteria used to interpret the supplied evidence."),
    _keep("task_context.qualification_task", "Fixed qualification instruction, when present."),
    _keep("task_context.decision_instruction", "What this call must return."),
    _keep("task_context.review_scope", "Planning vs control review; changes the legal action set."),
    _keep("task_context.dispatch_slots", "How many launches are allowed."),
    _keep("task_context.idle_worker_gpus", "Free GPU workers at the decision snapshot."),
    _keep("task_context.standby_requested", "Estimated spare GPU workers when this decision arrives."),
    _keep("task_context.capacity_until_next_decision", "Controller-recorded worker GPU capacity until the next "
          "decision: expected seconds, workers, idle workers, covered and free GPU-minutes; null when unknown."),
    _keep("task_context.current_time_unix", "Clock the lease arithmetic uses."),
    _keep("task_context.active_work", "Live work identity, due-review subjects and sourced operational progress; bounded by active work, not archive length."),
    _keep("task_context.allocation_remaining_wall_s", "Remaining wall time."),
    _keep("task_context.llm_budget", "Recorded provider spend, remaining allowance and unresolved-call state."),
    _keep("task_context.context_budget_kb", "The dynamic-block budget this request was packed under "
          "(trex.llm.context_blocks); one number."),
    # `core_view` reduces these three at tier 38, so they are declared COMPACT with the
    # core form they actually take, not KEEP ("always transmitted whole").
    _compact("task_context.observation_protocols", "All observation protocols with current execution states/reasons: an observation request naming "
                                                   "another protocol is rejected.",
             [(42, "core: kind, executable, input_forms, qualified and observation_card (effective samples/cost/scope) per protocol", "core_task_context")],
             recover="summary_ref; every protocol id and its executability stay shown"),
    _keep("task_context.shared_native_parameters", "Native domains factored out of the Complexa variants (lossless); "
                                                   "part of the action contract.", notes="core only"),
    _keep("task_context.utilization", "A10 idle-by-cause view; fixed keys, one per cause."),
    _compact("task_context.geometry_reviews", "Counts/status only.",
             [(42, "core: scalar members only (nested lists/dicts dropped)", "core_task_context")],
             recover="summary_ref"),
    _compact("task_context.advisory_observations", "Counts/status only.",
             [(42, "core: scalar members plus the kept counts", "core_task_context")],
             recover="summary_ref"),
    _keep("task_context.ph_tau", "Blinded tau state: counts and status only, never a lambda>0 value."),
    _keep("task_context.previous_rejections_coverage", "shown/total of the rejection receipts.", recomputed=True),
    _keep("task_context.active_question_coverage", "shown/total of the active questions.", recomputed=True),
    _keep("task_context.target", "One target view: exact frozen chains, hotspots and constraints plus physical identity; only residue mapping detail is summarized."),

    # ---- task_context: compacted members ---------------------------------
    _compact("task_context.methods", "Per-family mechanism, input/output meanings and the verified live "
                                     "execution contract. Parameter domains and current availability stay exact.",
             [(19, "Structural: same method paths in the system STATIC CONTEXT keep mechanism/input/output "
                   "meanings, output bounds and fixed-size receipt notes; live availability/native domains "
                   "remain in the body", "static_compact"),
              (23, "non-executable method descriptions reduce to source-bound metadata; inputs, output "
                   "meanings and the entire execution contract stay", "nonexecutable_cards"),
              (33, "all method descriptions may reduce; inputs, output meanings and execution stay", "all_cards"),
              (42, "core methods retain descriptions, exact native domains/default meanings, required inputs, "
                   "output semantics and current availability", "core_task_context"),
              (45, "receipt_notes may become a source-bound hash stub; method contract remains", "core_emergency")],
             grows=True, recover="static_context_refs.method_cards, static_context_refs.capability_notes, context_indexes.proton_plans",
             notes="Static description and live fields share methods.<family> paths and are disjoint in transport; "
                   "the validation payload merges only the same transmitted facts."),
    _compact("task_context.action_schema", "The Supervisor's legal actions, fields and enums.",
             [(19, "Structural: system STATIC CONTEXT entries omitted for the Planner; Supervisor prose duplicated by "
                   "the system rules omitted, every field and enum kept", "static_compact"),
              (22, "Planner only: the entries its own prompt cites (allowed_subject_kinds); the Planner "
                   "returns cards, not actions (every Planner view)", "planner_action_schema"),
              (42, "prose duplicated by the system rules dropped; every field and enum kept", "core_task_context")],
             recover="the Supervisor system prompt restates the contract",
             notes="Structural: entries equal to the code constant ACTION_SCHEMA travel in the system prompt STATIC "
                   "CONTEXT block; observation-dependent entries stay in the body"),
    _compact("task_context.input_rows", "Per-design measured rows: the primary evidence. Numbers are never "
                                        "rounded; only the number of rows shown is reduced.",
             [(9, "target-frame: newest 8 rows; dependency rows protected", "stream_rows_8"),
              (10, "target-frame: protected rows only", "stream_rows_0"),
              (20, "Structural: protected rows plus the 8 highest-priority others (trex.llm.row_priority); the rest "
                   "become exact input_row_index entries", "priority_rows_8"),
              (21, "Structural: protected rows only; every other row becomes an exact input_row_index entry",
               "priority_rows_0"),
              (28, "12 row stubs (exact refs and metrics)", "row_stubs_12"),
              (34, "8 row stubs", "row_stubs_8"),
              (42, "6 core row stubs plus every protected row", "core_task_context"),
              (44, "1 core row stub plus every protected row", "core_minimum")],
             grows=True, recover="input_row_coverage.index_ref names every row",
             notes="The row counts above are the cap on NON-protected rows. An "
                   "active_question_dependency row survives every declared tier, core_minimum and "
                   "core_emergency included; if the protected set alone does not fit, the call fails as "
                   "context_ceiling rather than dropping it. Structural: rows arrive in priority order "
                   "(protected, registered admissible parents, strict, one per near-miss cluster, per-family "
                   "closest to strict, newest; trex.llm.row_priority), at most context_limits full_row_cap (24) "
                   "in full, and are reduced after the static block (tier 19), never before it"),
    _compact("task_context.input_row_index", "Structural: the rows not transmitted in full, in priority order, as exact "
                                             "entries (ref parts, generating family, class, canonical strict "
                                             "metrics) the model can cite by ref.",
             [(20, "rows demoted by priority_rows_8 enter at the front; entries beyond the cap leave from the "
                   "tail and are counted in not_listed", "priority_rows_8"),
              (21, "rows demoted by priority_rows_0 enter at the front; same cap", "priority_rows_0"),
              (41, "16 entries (tail removed, counted)", "row_index_16"),
              (44, "4 entries (tail removed, counted)", "core_minimum")],
             grows=False, recover="task_context.presentation.context_indexes.input_rows names every row",
             notes="bounded by row_priority.INDEX_CAP (24), never by the archive; the legend travels in the "
                   "system prompt STATIC CONTEXT block"),
    _compact("task_context.batch_conditions", "The original decision conditions of the shown rows' batches, once "
                                              "per batch (each row cites its batch_id); the text is never altered.",
             [(9, "target-frame: the batches of the rows stream_rows_8 keeps", "stream_rows_8"),
              (10, "target-frame: the batches of the protected rows", "stream_rows_0"),
              (20, "Structural: the batches of the rows priority_rows_8 keeps", "priority_rows_8"),
              (21, "Structural: the batches of the protected rows", "priority_rows_0"),
              (28, "the batches of the 12 row stubs", "row_stubs_12"),
              (34, "the batches of the 8 row stubs", "row_stubs_8"),
              (42, "the batches of the core row stubs", "core_task_context"),
              (44, "the batches of the core_minimum rows", "core_minimum")],
             grows=False, recover="task_context.presentation.context_indexes.input_rows",
             notes="bounded by the shown input_rows, never by the archive; the emergency step keeps it with "
                   "input_rows (EMERGENCY_CONTRACT)"),
    _keep("task_context.input_row_coverage", "shown/total/index_ref: tells the model what it is not seeing.",
          recomputed=True, notes="Structural: priority.available/transmitted per class; row_legend travels in the system "
                                 "prompt STATIC CONTEXT block (FULL form; static_compact omits it, as the original core did)"),
    _keep("task_context.static_context", "Structural: which members travel in the system prompt STATIC CONTEXT block, "
                                         "its form (full/compact) and sha256.", recomputed=True),
    _compact("task_context.decision_episode_memory", "What was decided and what came back; unresolved episodes and "
                                                     "the latest operational failure are protected.",
             [(7, "newest 4 removable episodes", "recent_episodes_4"),
              (8, "protected episodes only", "recent_episodes_0"),
              (27, "8 episode stubs", "episode_stubs_8"),
              (35, "4 episode stubs", "episode_stubs_4"),
              (42, "3 core episode stubs", "core_task_context"),
              (44, "1 core episode stub", "core_minimum")],
             grows=True, recover="context_indexes.decision_episodes",
             notes="compact context: caps apply only to optional episodes; mandatory episodes retain their current form at every tier"),
    _compact("task_context.active_question_memory", "Open questions awaiting evidence; pending_execution first.",
             [(30, "8 question stubs", "question_stubs_8"),
              (36, "4 question stubs", "question_stubs_4"),
              (42, "4 core question stubs", "core_task_context"),
              (44, "1 core question stub", "core_minimum")],
             grows=True, recover="context_indexes.active_questions",
             notes="compact context: pending-execution questions retain their current form at every tier"),
    _compact("task_context.paired_proton_groups", "Paired lambda comparisons; incomplete/active groups protected, "
                                                  "the tau blinding keeps every lambda>0 value out regardless.",
             [(11, "recent-only groups removed", "recent_groups"),
              (29, "4 group stubs", "group_stubs_4"),
              (42, "2 core group stubs", "core_task_context"),
              (44, "1 core group stub", "core_minimum")],
             grows=True, recover="context_indexes.paired_proton_groups"),
    _compact("task_context.proton_plans", "Prepared Stage A blocks; a Proton launch must name a plan and its parent.",
             [(15, "newest 4 plans", "proton_plans_4"),
              (42, "4 core plans keeping center_plan_id and parent_ref", "core_task_context"),
              (44, "1 core plan", "core_minimum")],
             grows=True, recover="context_indexes.proton_plans lists every plan with its parent_ref"),
    _compact("task_context.evaluation_state", "Barrier, evaluator health, budget and the open batches. The "
                                                 "largest archive-linear member: one entry per batch ever opened.",
             [(12, "closed batches removed", "closed_batches"),
              (31, "newest 8 open batches as counts", "open_batches_8"),
              (42, "core: barrier lists become counts, canaries a count, 8 open batches with lease fields", "core_task_context")],
             grows=True, recover="summary_ref field evaluation_state; subject_watermark.ref"),
    _compact("task_context.leases", "Lease state of the open batches (Supervisor extends them).",
             [(12, "leases of closed batches removed", "closed_batches"),
              (31, "leases follow the kept open batches", "open_batches_8"),
              (42, "Supervisor: merged into the open batch entry; Planner core: dropped (cards never act on leases)", "core_task_context")],
             grows=True, recover="summary_ref field evaluation_state"),
    _compact("task_context.subjects", "Legal subject_ref local IDs; one per batch ever opened, plus a control "
                                      "review's pending standby launches.",
             [(12, "subjects of closed batches removed", "closed_batches"),
              (42, "core: local IDs of the kept open batches and of the pending standby launches", "core_task_context")],
             grows=True, recover="subject_watermark.ref lists every subject"),
    _compact("task_context.parent_supply", "PH admission supply, the PH-P1 receipt and the registry.",
             [(16, "newest 4 admissions", "admissions_4"),
              (17, "newest 4 unavailable registry items", "registry_items_4"),
              (18, "newest 4 registry parents", "registry_parents_4"),
              (42, "core: status, counts, admission_detail_ref, compact ph_p1_qualification, clipped pilot budget", "core_task_context"),
              (45, "hash stub", "core_emergency")],
             grows=True, recover="parent_supply.admission_detail_ref"),
    _compact("task_context.previous_rejections", "Why earlier actions were rejected; prevents repeating them.",
             [(14, "newest 2 receipts", "rejections_2"),
              (42, "2 core receipts (code, clipped reason, detail_ref)", "core_task_context"),
              (44, "1 core receipt", "core_minimum")],
             grows=True, recover="each receipt's detail_ref"),
    _compact("task_context.detail_refs", "Citable refs. Not the archive-linear enumeration -- the "
                                         "transmitted list is the load-bearing refs only (summary_ref, the context "
                                         "indexes, the static refs, the shown input rows, and the dependencies of "
                                         "open questions, unfinished paired comparisons, retained episodes and "
                                         "rejection receipts). The census of everything else "
                                         "is presentation.detail_ref_catalog.",
             [(6, "summary_ref only", "detail_catalog"),
              (42, "summary_ref only", "core_task_context")],
             grows=False, recover="context_indexes.* name every member; any shown ref is still valid",
             notes="bounded by the declared CAPS/LIMITS of the collections it serves, not by archive size; "
                   "presentation.detail_ref_catalog states total/by_kind/by_family (row_sha256 cannot be "
                   "constructed, only copied)"),
    _compact("task_context.decision_focus", "What changed since the previous decision, and what is affordable.",
             [(5, "added/changed refs dropped, counts kept", "focus_refs"),
              (42, "core: bottlenecks capped, resources, change counts, affordable options, and the "
                   "compact evidence_readiness block (counts, the capped ids of the launches below "
                   "their obligation, one rule line)", "core_task_context")],
             grows=True, recover="context_indexes.input_rows",
             notes="evidence_readiness survives into the core: it states the per-launch "
                   "evaluation obligation the system prompt summarises"),
    _compact("task_context.supply_signals", "Measured root/near-miss supply (PH supply where the campaign runs a "
             "pH lane); the main allocation signal.",
             [(42, "core: measured values flattened, per-axis n_failing and min_gap only", "core_task_context")],
             grows=False, recover="summary_ref"),
    _compact("task_context.reviewed_priors", "Explicitly selected goal/common claims, conditions and sources.",
             [(19, "STATIC CONTEXT keeps selected claims and linked sources; removes duplicate objectives", "static_compact"),
              (42, "core: same direct facts plus detail_ref; never hash-only", "core_task_context")],
             recover="static_context_refs.reviewed_priors",
             notes="Structural: travels in the system prompt STATIC CONTEXT block; the body keeps sha256 + detail_ref"),
    _compact("task_context.presentation", "Presentation receipt: form, index refs, static refs and their meaning.",
             [(42, "core presentation block", "core_task_context")],
             recover="the block itself carries context_indexes and static_context_refs"),

    # ---- evidence members -------------------------------------------------
    _compact("evidence.recent_ticks_history", "Recent tick summaries; superseded by decision_episode_memory.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True, recover="summary_ref"),
    _compact("evidence.route_values", "Per-route values with selected diagnostic feedback and shared identity.",
             [(1, "last 4 values and last 4 feedback independently; shared rows once", "evidence_summaries_4"),
              (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True, recover="summary_ref"),
    _compact("evidence.design_examples", "Selected designs with exact sources and ranked selection roles.",
             [(1, "bounded selection-role union", "evidence_summaries_4"),
              (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True, recover="summary_ref"),
    _compact("evidence.independent_evaluations", "Advisory independent scores.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True, recover="summary_ref"),
    _compact("evidence.diagnostic_metric_stats", "Observed method diagnostic distributions; raw units, no SU credit.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True, recover="summary_ref"),
    # Compact forms of the two collections above (modern-reasoning view), small and bounded.
    _keep("evidence.diagnostic_metric_table",
          "Every observed method diagnostic distribution as [p25, median, p75], grouped by source families with n; "
          "exact archived values, raw units, no SU credit. Bounded by the enabled families' metric names.",
          notes="kept in the core"),
    _keep("evidence.design_example_index",
          "One line per selected design (lifetime best, lifetime near-miss, recent pattern): exact result ref, "
          "generating family, selection ranks, the three strict metrics and the dominant deficit axis. Bounded "
          "by the selection limits.", notes="kept in the core"),
    _keep("evidence.execution_failure_summary",
          "Compact failure view of execution_realization: per-family failure categories, dispatch failure and "
          "deferral counts, lease floors, and the newest failed/stopped/no-result launches with route and exact "
          "ref. Bounded by the enabled families and FAILURE_LINES.", notes="kept in the core"),
    # Preserve whole-archive totals and the bounded union of execution examples.
    _keep("evidence.execution_realization",
          "Existing dispatch history and per-family recorded starts, whole-history failure categories, "
          "all current jobs, selected recent/failure/SU executions, exact shared parent context and optional runtime diagnostics. "
          "Examples retain their settings, outcomes, costs and exact sources. Started events retain "
          "their non-chain dispatch scope; failure counts are result-record counts.",
          notes="all selected examples and both operational observations survive core/emergency"),
    _keep("evidence.family_route_accounting",
          "Whole-run generating-family SU, recorded/settled route costs and scoped attribution. "
          "Three counts derive from the full frozen route table; family efficiency sums its route denominators. Independent observations retain their original scope.",
          notes="complete family view survives core/emergency; count source is summary_ref.route_ledger, independent observations are summary_ref.family_route_accounting"),
    _keep("evidence.family_comparison",
          "Per enabled family: recorded route GPU-h, evaluated designs, strict rows, owned SU, SU per GPU-h, its 90% Poisson "
          "interval and an evidence label (measured/not_ruled_out/below_best/unknown). Derived from family_route_accounting; "
          "one short row per family.",
          notes="bounded by the enabled family count; survives core/emergency with family_route_accounting"),
    _compact("evidence.axis_stats", "Optional archived pooled axis statistics, absent from the default role view.",
             [(38, "report-only; scoped route outcomes and selected result metrics drive decisions", "core_evidence")],
             recover="summary_ref"),
    # Advisory observation memory (trex.observations.memory; self-contained rows for the retention-tier merge).
    _keep("evidence.advisory_observation_summary",
          "Cumulative advisory R/mouse evidence per kind x generating family (observation counts by status, R "
          "per-model aggregate verdicts, number of supporting models). Bounded by kinds x families x verdict "
          "values, never per-design; advisory, never strict/SU.", notes="kept in the core"),
    _compact("evidence.advisory_prediction_designs",
             "Latest R result per design (newest 16 designs) with exact design/canonical-L/protocol refs and the "
             "per-model per-seed raw diagnostics and verdicts.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")],
             recover="summary_ref (EvidenceSummary.advisory_prediction_designs); each item's detail_ref (observation receipt)"),
    _compact("evidence.advisory_mouse_designs",
             "Latest mouse result per design (newest 16 designs), a window separate from R.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")],
             recover="summary_ref (EvidenceSummary.advisory_mouse_designs); each item's detail_ref"),
    # Novelty credit (trex.observations.novelty_credit), same ladder as the R/mouse memory:
    # the aggregate credits are KEEP (bounded by cluster states x owning families), the per-design
    # list is COMPACT at the existing optional-collection tiers.
    _keep("evidence.novelty_credit",
          "Secondary reported credit beside SU: eligible_SU (and the natural_like/unresolved complements; the "
          "three sum to SU), campaign level and per generating family with SU's one-owner rule and per-GPU-h "
          "rule, plus design counts by class x verdict. Bounded by families x cluster states, never per-design; "
          "a STRUCTURAL proxy (not the submission filter), never the state classifier, selector, quotas or SU.",
          notes="kept in the core"),
    # Bounded by construction (exact counts by status + the newest 16 held rows).
    _keep("evidence.structural_label_conflicts",
          "Complete canonical L rows held for a typed label/raw-value conflict (label_value_conflict) or invalid "
          "metrics (invalid_complete_metrics): exact counts by status and the newest held rows; they earn no SU, "
          "eligible SU or near-miss credit until resolved.", notes="kept in the core"),
    _compact("evidence.novelty_designs",
             "Structural novelty proxy per strict / near-miss design (window of the newest strict, then near-miss "
             "designs): verdict novel/natural_like/unknown or pending, qTM_cov70, top PDB hit, exact result and "
             "receipt refs.",
             [(1, "newest 4", "evidence_summaries_4"), (3, "counts only", "evidence_summaries_0"),
              (38, "dropped from the core", "core_evidence")], grows=True,
             recover="summary_ref (EvidenceSummary.novelty_designs); each item's receipt_ref (novelty receipt row)"),
    # A bare invalid_final_rows count would let a family whose draws are mostly target
    # fragments keep looking cheap per design. Constant-size by construction -- one count
    # per rejection label per family, never a row list -- so it is KEEP like the other
    # whole-archive totals rather than something the packer can drop under pressure.
    _keep("evidence.invalid_final_health", "Invalid native finals broken out by rejection label and by family "
                                           "(whole-archive, whole-run family layer; the denominator is that "
                                           "family's own admitted_finals + invalid_finals). One count per label "
                                           "per family, never per-design.", notes="kept in the core"),
    # Route ledger: one row per exact generator route, bounded in the view (context_blocks.CAPS["routes"]),
    # each row a fixed set of counts + the route's full validated config; the only per-route view that
    # survives packing, so it is KEEP and in the packed core.
    _keep("evidence.route_ledger", "Per exact generator route: full config, root family, launches by execution "
                                   "state, finals, canonical L admitted/complete/incomplete, strict/near-miss rows, "
                                   "owned SU, native vs canonical-L GPU-h. Bounded route count; observation routes "
                                   "excluded.", notes="kept in the core"),
    _keep("evidence.statistics_scope", "Which denominator each surviving statistic has (recent progress uses its recorded window; "
                                       "family accounting = whole-run attributed evidence). Carried into the core, "
                                       "where evidence.presentation does not survive.",
          notes="kept in the core"),
    # `core_evidence` replaces this block with the two lines the core needs
    # (full_summary_ref and statistics_scope), so it is not KEEP either.
    _keep("evidence.full_summary_ref", "Core EvidenceSummary identity, carried from presentation."),
    _compact("evidence.presentation", "Evidence presentation receipt, including full_summary_ref.",
             [(38, "core: full_summary_ref and statistics_scope carried beside the statistics", "core_evidence")],
             recover="evidence.full_summary_ref is the same ref; the rest is in the EvidenceSummary row"),
)

#: Steps outside the table for the case where the fully compacted core
#: still does not fit. After them ``pack`` raises the typed ceiling error.
LAST_RESORT = ("core_minimum", "core_emergency")

#: Declared catch-all: a measured scalar on ``evidence`` (never a dict or a list) that
#: is genuinely small. ``_core_evidence`` keeps exactly these, so they are KEEP by
#: construction -- which is only safe while they cannot grow, hence the length cap: a
#: longer string is reported as unclassified so it has to be declared on its own row.
EVIDENCE_SCALAR_MAX_CHARS = 4096
EVIDENCE_SCALAR = _keep("evidence.<measured scalar>",
                        "Run-level measured scalar (counts, fractions, short status strings up to "
                        f"{EVIDENCE_SCALAR_MAX_CHARS} characters); kept in the core because it is the cheapest "
                        "decision signal there is.")

_BY_PATH = {rule.path: rule for rule in POLICY}
if len(_BY_PATH) != len(POLICY):  # pragma: no cover - table authoring guard
    raise AssertionError("retention policy has duplicate paths")


def classify(path: str, value=None) -> Rule | None:
    """The declared rule for ``path``; ``None`` means the table does not classify it."""
    rule = _BY_PATH.get(path)
    if rule is not None:
        return rule
    if path.startswith("evidence.") and not isinstance(value, (dict, list)):
        if isinstance(value, str) and len(value) > EVIDENCE_SCALAR_MAX_CHARS:
            return None  # an unbounded string is a growing member, not a measured scalar
        return EVIDENCE_SCALAR
    return None


#: Containers whose direct members the table classifies individually.
CLASSIFIED_CONTAINERS = ("task_context", "evidence")


def paths(body) -> list:
    """Every key path the table is expected to classify, in a deterministic order."""
    out = []
    for key in sorted(body):
        out.append(key)
        value = body[key]
        if key in CLASSIFIED_CONTAINERS and isinstance(value, dict):
            out.extend(f"{key}.{inner}" for inner in sorted(value))
    return out


def value_at(body, path):
    """The member ``path`` names in ``body`` (one level of nesting)."""
    head, _, tail = path.partition(".")
    value = body.get(head)
    return value.get(tail) if tail and isinstance(value, dict) else value


def unclassified(body) -> list:
    """Key paths of ``body`` that the table does not classify (a build failure)."""
    return [p for p in paths(body) if classify(p, value_at(body, p)) is None]


def ordered_steps(implementations: dict) -> tuple:
    """The packing order declared by the table: ``((step_name, fn), ...)``.

    Every step a ``COMPACT``/``DROP`` row names must exist in ``implementations``,
    and every implementation must be named by the table or be a ``LAST_RESORT``
    step -- otherwise a reduction would run that nothing declares.
    """
    tiers: dict = {}
    for rule in POLICY:
        for tier, _, step in rule.stages:
            if tiers.setdefault(step, tier) != tier:
                raise AssertionError(f"retention policy gives step {step!r} two tiers")
    declared = set(tiers) | set(LAST_RESORT)
    missing = declared - set(implementations)
    if missing:
        raise AssertionError(f"retention policy names unimplemented steps: {sorted(missing)}")
    undeclared = set(implementations) - declared
    if undeclared:
        raise AssertionError(f"packing steps no retention rule declares: {sorted(undeclared)}")
    for position, step in enumerate(LAST_RESORT, start=max(tiers.values()) + 1):
        tiers[step] = position
    return tuple((step, implementations[step]) for step in sorted(tiers, key=lambda s: (tiers[s], s)))
