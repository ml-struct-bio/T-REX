"""Frozen dataclasses for append-only campaign records. Optional record types support
extensions without requiring every campaign to produce them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

from .identity import RecordRef

ModeName = Literal["exploit", "rescue", "explore"]
RefilterRole = Literal[
    "canonical_score_conversion",
    "parent_model_refold",
]
StateLabel = Literal[
    "productive", "productive_duplicate",
    "rescue_rich", "stalled", "deep_stall", "low_evidence",
]
CalibrationStatus = Literal["frozen", "provisional", "uncalibrated"]
ParentStratum = Literal[
    "strict_parent",
    "near_pass_parent",
    "weak_scientific_parent",
    "raw_only_external",
    "infrastructure_only_artifact",
]
CreditStatus = Literal["provisional_until_control", "credited", "no_credit"]


def _record_dict(values: list[tuple[str, Any]]) -> dict[str, Any]:
    # asdict calls this for dataclasses, including nested records.
    # Omit absent optional dataclass blocks; raw dictionaries and recorded {} stay exact.
    return {key: value for key, value in values
            if key not in {"feedback", "startup_grant"} or value is not None}


def _to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        value = {k: _to_dict(v) for k, v in asdict(obj, dict_factory=_record_dict).items()}
        if isinstance(obj, EvidenceSummary) and obj.resolved_evaluation_policy is None:
            value.pop("resolved_evaluation_policy", None)
        return value
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Calibration / runtime / target
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricCalibration:
    metric: str
    source: str
    backend: str
    model_digest: str
    calibration_status: CalibrationStatus
    threshold_raw: float
    threshold_calibrated: float
    direction: Literal["increase", "decrease"]
    near_pass_margin: float
    fit_data_scope: str
    fit_date: str


@dataclass(frozen=True)
class RuntimeBucket:
    bucket_id: str
    container_digest: str | None
    ckpt_digests: dict[str, str]
    scoring_script_digest: str | None
    calibration_version: str
    created_at: str


@dataclass(frozen=True)
class TargetConstraint:
    target_id: str
    target_class: str
    hotspots: list[str] = field(default_factory=list)
    forbidden_surfaces: list[str] = field(default_factory=list)
    chain_ids: list[str] = field(default_factory=list)
    assay_geometry: str | None = None
    developability_filters: dict[str, Any] = field(default_factory=dict)
    panel_size_K: int = 8


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultRecord:
    result_id: str
    parent_ids: list[str]
    target_id: str
    method_family: str
    metrics: dict[str, float]
    gpu_h: float
    exit_status: Literal["ok", "timeout", "nonzero_exit", "no_artifacts", "interrupted"]
    bins: dict[str, str] = field(default_factory=dict)  # foldseek/contact/epitope/seq
    artifacts: dict[str, str] = field(default_factory=dict)  # PDB/CIF/score paths
    tick_id: str | None = None  # Originating dispatch round; None if unknown, never the collection round.


# ---------------------------------------------------------------------------
# Evidence summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisStat:
    pass_count: int
    near_pass_count: int
    fail_count: int
    median_raw: float | None
    median_deficit: float | None
    calibration_status: CalibrationStatus
    n: int
    # Diagnostic counts use quality_threshold; below_accept_count uses the source
    # acceptance threshold. These fields remain at defaults for the canonical
    # qualification measurements.
    pass_threshold: float | None = None
    quality_threshold: float | None = None
    below_accept_count: int = 0
    # Diagnostic axes are source-scoped. Keep carrier provenance with the
    # aggregate so the LLM cannot
    # silently translate one family's diagnostic blocker into another family's
    # unrelated knob.
    source_families: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DiagnosticMetricStat:
    """Observed method-metric distribution; no grades or stored sample total."""
    median_raw: float | None
    p25_raw: float | None
    p75_raw: float | None
    source_families: dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        from .evidence.counts import source_observation_count
        return source_observation_count(self.source_families)


@dataclass(frozen=True)
class JointPatternCount:
    axes: tuple[str, str]
    pattern: Literal[
        "both_pass", "both_fail", "A_pass_B_fail", "A_fail_B_pass", "both_near_pass"
    ]
    count: int


@dataclass(frozen=True)
class DesignExample:
    """One selected result, with scoped selection ranks and distinct source roles."""
    result_id: str
    family: str
    selected_as: dict[str, int]
    metrics: dict[str, float]
    axis_deficits: dict[str, float]
    dominant_deficit_axis: str | None
    result_ref: RecordRef | None = None
    config_delta: dict[str, Any] = field(default_factory=dict)
    record_parent_ids: list[str] = field(default_factory=list)
    generating_result_id: str | None = None
    execution_parent_result_id: str | None = None
    execution_parent_ref: dict[str, Any] | None = None
    joint_pattern_label: str | None = None
    diagnostic_blocking_axis: str | None = None
    su_bin: str | None = None
    operator_id: str | None = None


@dataclass(frozen=True)
class RouteValueSummary:
    """Cost-normalized value for an observed adaptive route.

    This preserves exact route scope. Family-level rows answer
    "which backend family is paying off?", while route rows answer "which exact
    config / parent-context route is buying NEW Foldseek SU per worker-GPU-h?".
    Canonical structure_refilter score-conversion is charged to the upstream
    route; structure_refilter itself remains scoring plumbing unless the row is
    an intentional parent_model_refold advisory route.
    """

    strategy_key: str
    scope: str                           # "family" | "route"
    family: str
    root_family: str | None
    action_family: str
    scoring_family: str | None
    operator_id: str | None
    config_signature: str
    # Human/audit-facing route role. This prevents the physical backend name
    # (especially structure_refilter) from hiding the scientific action:
    # official AF2 score conversion or intentional AF2 parent-model refold.
    route_role: str | None = None
    # Raw refilter role when a refilter-like action/scorer participated in this
    # route; kept alongside route_role for exact audit/provenance checks.
    refilter_role: str | None = None
    config_delta: dict[str, Any] = field(default_factory=dict)
    parent_strategy_key: str | None = None
    route_gpu_h: float = 0.0
    generator_gpu_h: float = 0.0
    canonical_refilter_gpu_h: float = 0.0
    # Terminal canonical AF2 records, including failed attempts. This
    # counter is the conservative admission budget; it is not sample size.
    canonical_score_conversion_count: int = 0
    # None means validity coverage is unavailable.
    canonical_score_conversion_valid_count: int | None = None
    canonical_score_conversion_incomplete_count: int | None = None
    attempts: int = 0
    completions: int = 0
    strict_count: int = 0
    new_su: int = 0
    # Record-window marginal SU signal. The record_recent window is the last N
    # ResultRecords, which is responsive but can be misleading for delayed
    # score-conversion routes unless the generator parent GPU-h is charged.
    # Decision paths must prefer gpu_recent or a guarded fallback; medium_recent
    # is a delayed-feedback guard, not the primary rank score.
    record_recent_new_su: int = 0
    record_recent_route_gpu_h: float = 0.0
    record_recent_new_su_per_route_gpu_h: float | None = None
    # Lifetime route yield, distinct from the record-window rate above.
    new_su_per_route_gpu_h: float | None = None
    # Worker-GPU-hour recent signal. This complements the record window above so
    # cheap high-throughput routes are not compared to slow routes on a different
    # notion of "recent".
    new_su_recent_gpu: int = 0
    gpu_recent_route_gpu_h: float = 0.0
    gpu_recent_new_su_per_route_gpu_h: float | None = None
    # Secondary worker-GPU-hour window for delayed-feedback routes. This is
    # evidence only: Selector uses it to avoid premature cooldown, not as the
    # primary rank score over the short gpu_recent window.
    medium_recent_new_su: int = 0
    medium_recent_route_gpu_h: float = 0.0
    medium_recent_new_su_per_route_gpu_h: float | None = None
    near_miss_count: int = 0
    near_miss_recent: int = 0
    strict_per_su: float | None = None
    duplicate_bin_fraction: float | None = None
    # promote | healthy | diversify | defer | collapse_risk | untried | plumbing
    # diversify = productive route that is still buying SU, but strict binders are
    # starting to collapse into too few Foldseek bins; keep it alive while
    # penalizing same-route repeats.
    status: str = "observed"
    # Marginal status is the SU/GPU-h decision label. Duplicate features are only
    # warnings here: "dry_duplicate" requires duplicate pressure AND decayed
    # marginal new-SU/GPU-h, while "productive_but_duplicate" means keep buying
    # SU from the route.
    marginal_status: str = "observed"
    # Diagnostic-only generators do not prove or fail strict/SU until their
    # accepted artifacts are canonical AF2 score-converted. Keep this visible so
    # the LLM and Selector do not treat an unscored route as scientifically dry.
    pending_score_conversion_count: int = 0
    # Subset of pending_score_conversion_count with native/proxy evidence
    # strong enough to protect awaiting_score_conversion status. Bulk
    # low-value backlog stays visible but must not keep a dry route alive.
    pending_promising_score_conversion_count: int = 0
    # Canonical cross-family quality, evaluated once per trusted Foldseek bin.
    # These fields are secondary evidence only: SU/GPU-h remains primary.
    strict_quality_n_unique_bins: int = 0
    strict_quality_median: float | None = None
    strict_quality_p25: float | None = None
    strict_quality_axis_margins: dict[str, float] = field(default_factory=dict)
    # Auxiliary route-level diagnostic progress. This never mints SU and never
    # outranks new SU/GPU-h; it keeps a no-SU route scientifically credible when
    # normalized diagnostic axes are near-pass or improving.
    diagnostic_improvement_score: float = 0.0
    diagnostic_improvement_axes: list[str] = field(default_factory=list)
    diagnostic_improvement_n: int = 0
    diagnostic_progress: dict[str, Any] = field(default_factory=dict)
    evidence_refs: list[str] = field(default_factory=list)
    # Selected diagnostic feedback; order is independent of the route-value rank.
    # Missing means unselected/unavailable, not zero failures. Shared identity is
    # owned by this row; counts with different populations remain inside feedback.
    feedback: dict[str, Any] | None = None


#: EvidenceSummary fields kept out of every LLM-facing evidence view and snapshot row.
EVIDENCE_CONTROLLER_ONLY_FIELDS = ("su_anchor_result_id", "su_anchor_tick")


@dataclass(frozen=True)
class _EvidenceIdentity:
    tick_id: str  # Observation/decision round of this summary, not each result's dispatch round.
    target_id: str
    target_class: str


@dataclass(frozen=True)
class _EvidenceFields:

    # budget
    elapsed_wall_h: float
    remaining_wall_h: float
    completed_children: int
    pending_children: int
    recorded_gpu_h_total: float

    # success / novelty
    strict_count: int
    run_su_count: int
    run_su_count_delta: int | None
    su_per_gpu_h_recent: float | None
    duplicate_fraction: float | None
    top_bin_share: float | None

    axis_stats: dict[str, AxisStat]
    joint_patterns: list[JointPatternCount]
    near_miss_count: int

    # Planner-owned advisory state label (trex.state_assessment); None from the reducer
    state_label: StateLabel | None

    # Union of the existing recent-pattern and lifetime best/near-miss selections.
    design_examples: list[DesignExample]

    # Strict/SU redundancy diagnostics. These are objective-aligned: strict_count
    # is raw canonical strict successes, while run_su_count is SU Foldseek
    # SU@TM0.6. A high ratio means the loop is making strict binders but re-mining
    # the same structural clusters, so raw strict_rate must not drive exploit.
    resolved_evaluation_policy: dict | None = None


    # Invalid native finals broken out BY LABEL and BY FAMILY, whole-archive.
    # `invalid_final_rows` is a bare count on every other path, so without this neither role
    # can see which family produces which rejection, and a family whose draws are mostly
    # target fragments still looks cheap per design. Shape:
    # {scope, denominator, by_family: {fam: {invalid_finals, admitted_finals,
    #  invalid_share, by_label: {label: n}}}, totals: {...}}. Constant-size.
    invalid_final_health: dict[str, Any] = field(default_factory=dict)

    # Structure-refilter role accounting. The physical backend may be the same
    # AF2 refold executor, but the scientific meaning is different:
    # automatic canonical score conversion after a diagnostic generator is not
    # the same as an LLM-selected parent-model refold/refinement action.
    refilter_role_health: dict[str, Any] = field(default_factory=dict)

    # Route-value ledger for adaptive allocation. Rows are registry/lineage
    # driven and include exact config signatures, so e.g. complexa_beam
    # beam_width=4 and beam_width=8 compete empirically. For
    # proteinmpnn_redesign routes, root_family preserves the original generator
    # that made the parent backbone while action_family remains
    # proteinmpnn_redesign.
    route_values: list[RouteValueSummary] = field(default_factory=list)


    # Actual method diagnostics, keyed by their source-specific metric names.
    # Singleton observations are retained; canonical qualification stays separate.
    diagnostic_metric_stats: dict[str, DiagnosticMetricStat] = field(default_factory=dict)

    # Recent campaign trajectory: state, results, and launched family/mode/settings.
    recent_ticks_history: list[dict] = field(default_factory=list)

    # Family-level execution realization, derived from archived
    # SupervisorDecision -> LaunchDecision -> DispatchRecord. It distinguishes proposals and
    # Selector choices from work that actually reached a worker. Unselected
    # proposals are allocation outcomes, not evidence of execution blockage.
    # One producer owns overall family counts, E/R/E-scoped mode_summary and
    # paired recent_started observations. work_records is attached by
    # the existing snapshot projection; no parallel dispatch summary is stored.
    execution_realization: dict[str, Any] = field(default_factory=dict)


    independent_evaluations: dict[str, Any] = field(default_factory=dict)

    # Strict-only clustering status and coverage. Missing trusted bins grant no SU
    # credit.
    foldseek_su_status: str = "ok"
    foldseek_su_coverage: float | None = None
    # "trusted" (no strict record, or this tick's SU pass covered every
    # one), "carried_forward" (failed/partial pass: SU and since-last-SU values are the
    # previous evidence's, advanced by this tick's GPU-h/ticks), "untrusted_no_prior"
    # or "disabled" (no SU pass configured).
    su_basis: str = "trusted"
    # Top SU Foldseek-SU bin share among recent raw strict records. This is
    # separate from top_bin_share, which is computed over all scored structures.
    # The selector can use the max of both signals: all-scored collapse catches
    # failure-mode convergence; strict-record concentration catches mined-out
    # live SU bins.
    strict_su_top_bin_share: float | None = None
    # Actual recent-window denominators of the two concentration statistics.
    # None means the denominator was not recorded.
    top_bin_sample_count: int | None = None
    strict_su_sample_count: int | None = None
    structural_diversity_profile: str = "legacy"
    clustering_receipts: dict = field(default_factory=dict)
    # One stored evaluation/accounting summary per evidence record. The live
    # task_context projects it for the roles; its archived copy omits this member.
    evaluation_state: dict = field(default_factory=dict)
    task_context: dict[str, Any] = field(default_factory=dict)
    # Advisory observation memory (trex.observations.memory): cumulative advisory R/mouse evidence. The summary is
    # per kind x generating family (bounded); the design lists keep the latest result per design
    # with exact refs, a separate window per kind. Advisory only: never strict/SU or a selector input.
    advisory_observation_summary: dict = field(default_factory=dict)
    advisory_prediction_designs: dict = field(default_factory=dict)
    advisory_mouse_designs: dict = field(default_factory=dict)
    # Novelty credit (trex.observations.novelty_credit): the STRUCTURAL novelty proxy (Foldseek
    # qTM_cov70 vs PDB; not the submission filter) as evidence. novelty_credit = the secondary reported
    # credit eligible_SU (+ natural_like_SU / unresolved_SU complements, summing to SU) beside SU
    # (campaign and per generating family, SU's one-owner rule); novelty_designs = per strict /
    # near-miss design verdict + measures + exact receipt ref (pending without a receipt).
    # Reported only: never the state classifier, selector, quotas or SU.
    novelty_credit: dict = field(default_factory=dict)
    novelty_designs: dict = field(default_factory=dict)
    # Label conflicts (trex.evidence.attribution.structural_label_conflicts): complete canonical L rows
    # held for a label/raw-value conflict or invalid metrics; they earn no SU, eligible SU
    # or near-miss credit. Empty when there is none.
    structural_label_conflicts: dict = field(default_factory=dict)
    # Structural dedup scoping: binder_chain; evidence rows without a recorded scope
    # reconstruct as legacy_or_unknown.
    structure_dedup_scope: str = "legacy_or_unknown"
    structure_dedup_fallback_count: int = 0
    # Whole-archive Foldseek provenance for duplicate_fraction/top_bin_share and
    # near-miss dedup. Kept separate from strict-only foldseek_su_* because the
    # two Foldseek calls can degrade independently.
    foldseek_archive_status: str = "legacy_or_unknown"
    foldseek_archive_coverage: float | None = None
    # Scope of duplication clustering, including recent-window size when applicable.
    foldseek_archive_result_scope: str = "lifetime_or_unknown"
    whole_archive_structure_dedup_scope: str = "legacy_or_unknown"
    whole_archive_structure_dedup_fallback_count: int = 0
    # Exact near-miss-only structural dedup provenance. This is separate from
    # foldseek_archive_* because cumulative per-family near_miss_yield must not
    # depend on a whole-archive/window collapse pass.
    near_miss_dedup_status: str = "legacy_or_unknown"
    near_miss_dedup_coverage: float | None = None

    # Sequence-diversity evidence for wet-lab panel selection. These metrics do
    # NOT change strict_success or run_su_count; they tell the Planner whether
    # the structurally unique winners are also sequence-diverse.
    # sequence_dedup_status: "ok" | "no_binary" | "failed" | "no_sequences" |
    #   "no_strict" | "disabled".
    sequence_dedup_status: str = "disabled"
    sequence_dedup_coverage: float | None = None
    seq_unique_strict_count: int | None = None
    seq_unique_strict_delta: int | None = None
    joint_struct_seq_unique_count: int | None = None
    seq_duplicate_fraction: float | None = None
    top_seq_bin_share: float | None = None

    # Live throughput uses elapsed wall time times worker slots, excluding the LLM GPU.
    # Route attribution separately uses recorded job compute.
    run_su_per_recorded_gpu_h_total: float | None = None
    worker_wall_gpu_count: float | None = None
    allocated_worker_gpu_h_total: float | None = None
    run_su_per_allocated_worker_gpu_h_total: float | None = None
    run_su_hwm: int | None = None
    run_su_hwm_delta: int | None = None
    run_su_hwm_per_allocated_worker_gpu_h_total: float | None = None
    # Worker compute and ticks since the last strict record that founded a new structural
    # cluster under the current clustering, or the SU high-water mark rose; a reclustering
    # decrease alone does not reset progress. Ticks count from the evidence tick that first
    # observed that record (not its launch tick); both share one anchor.
    gpu_h_since_last_su: float | None = None
    ticks_since_last_su: int | None = None
    # That anchor record (the archive-last founder; None before any SU) and
    # the evidence tick that first observed it as the anchor (0 before any SU: the run start).
    # Proton blinding can reveal a row later at an earlier archive position, so the observing tick
    # is recorded rather than inferred from GPU-h totals. An anchor no earlier row recorded counts
    # from this tick when it is newer in archive order than the previous anchor, and from its GPU-h
    # coverage tick when older (a reclustering merge). None in rows that do not record it. Controller
    # bookkeeping only: never in an LLM prompt (EVIDENCE_CONTROLLER_ONLY_FIELDS).
    su_anchor_result_id: str | None = None
    su_anchor_tick: int | None = None
    # Running workers' GPU-h not yet in recorded_gpu_h_total at this tick. A carried-forward
    # gpu_h_since_last_su advances by (completed + in-flight now) - (completed + in-flight then).
    # None when not recorded (read as 0).
    inflight_gpu_h: float | None = None
    # Charged accounting is retained only as raw reservation-overhead metadata
    # (wall × reserved GPUs, incl. vLLM + idle worker time). It is not used as
    # a throughput denominator or decision objective.
    charged_gpu_count: float | None = None
    charged_gpu_h_total: float | None = None
    charged_gpu_h_recent: float | None = None
    charged_gpu_h_scope: str = "unavailable"
    run_su_per_charged_gpu_h_total: float | None = None
    run_su_per_charged_gpu_h_recent: float | None = None

    # Concrete result_ids that still have a usable PDB/CIF artifact for
    # parent-required actions (proteinmpnn_redesign and structure_refilter).
    # Builder uses this as a launch gate so
    # LLM-cited concrete parents cannot pass feasibility and then skip at
    # dispatch because the structure artifact is missing.
    parent_artifact_result_ids: list[str] = field(default_factory=list)
    # Advisory outcomes grouped by diagnosed measurement and remediation.
    diagnosis_outcomes: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Compare advisory refolds with canonical parent scores. Report joined outcome
    # categories and example parents without changing qualification or SU credit.
    refold_probe_outcomes: dict[str, Any] = field(default_factory=dict)

    # Recent observations use the shared collection-time interval when recent_window_h
    # is set. Otherwise the standalone reducer uses the newest recent_window_size
    # result records. recent_window_records is the observed count in that window;
    # cumulative near-miss counts cover every archived result.
    recent_window_size: int | None = None
    recent_window_records: int | None = None
    # A wall-clock recent window (hours) and its worker-wall GPU-h denominator;
    # None means the record window above.
    recent_window_h: float | None = None
    # Sole stored recent allocated-worker denominator; unavailable allocation stays null.
    recent_allocated_worker_gpu_h: float | None = None
    near_miss_rows_recent: int | None = None
    near_miss_rows_total: int | None = None
    near_miss_clusters_total: int | None = None
    # Per strict axis, how many of the windowed records carrying it came from each
    # GENERATING family (one-owner rule of SU), so the window's axis rows name their sources.
    axis_generating_families: dict[str, dict[str, int]] = field(default_factory=dict)
    # Route ledger (trex.evidence.route_ledger; campaign tick only, reported
    # evidence): per exact generator route, and per generating family (one SU rate for every
    # generator, root credit, advisory runtime signals never enforced).
    route_ledger: dict = field(default_factory=dict)
    family_route_accounting: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceSummary(_EvidenceFields, _EvidenceIdentity):
    def __post_init__(self):
        from .evidence.route_views import stored_family_accounting
        object.__setattr__(self, "family_route_accounting",
                           stored_family_accounting(self.family_route_accounting))


# ---------------------------------------------------------------------------
# Hypothesis + actions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _HypothesisFields:
    hypothesis_id: str
    tick_created: int

    # Optional proposal context is explicit at construction.
    intent: str = field(default="structural_improvement", kw_only=True)
    comparison_refs: list[dict[str, Any]] = field(default_factory=list, kw_only=True)
    requested_observations: list[dict[str, Any]] = field(default_factory=list, kw_only=True)


@dataclass(frozen=True)
class HypothesisCard(_HypothesisFields):
    """One description and comparison entries; execution evidence lives elsewhere."""
    description: str
    # HypothesisCard.evidence_refs: evidence supporting this hypothesis proposal.
    evidence_refs: list[str]
    proposals: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class AliasedHypothesisCard(HypothesisCard):
    """Current proposals with provenance for the optional alias transport."""
    reference_origin: dict[str, Any] = field(default_factory=dict)


HYPOTHESIS_RECORD_TYPES = (HypothesisCard, AliasedHypothesisCard)


def _hypothesis_value(card, key, default=None):
    return card.get(key, default) if isinstance(card, dict) else getattr(card, key, default)


def hypothesis_comparison_refs(card) -> list[dict[str, Any]]:
    """Read exact comparison identities without their primary-role metadata."""
    refs = _hypothesis_value(card, "comparison_refs", [])
    if not isinstance(refs, list):
        raise ValueError("comparison_refs must be a list")
    unwrapped = []
    for index, item in enumerate(refs):
        if not isinstance(item, dict) or "ref" not in item or set(item) - {"ref", "primary"}:
            raise ValueError(f"comparison_refs[{index}] must contain ref and optional primary only")
        if not isinstance(item["ref"], dict):
            raise ValueError(f"comparison_refs[{index}].ref must be a typed reference object")
        if "primary" in item and not isinstance(item["primary"], bool):
            raise ValueError(f"comparison_refs[{index}].primary must be boolean")
        unwrapped.append(item["ref"])
    return unwrapped


def hypothesis_proposals(card) -> list[dict[str, Any]]:
    """Read proposed alternatives without repairing choices or their order."""
    value = _hypothesis_value(card, "proposals", [])
    return list(value) if isinstance(value, list) else []


def hypothesis_action_families(card) -> list[str]:
    return [
        proposal["method_family"] for proposal in hypothesis_proposals(card)
        if isinstance(proposal, dict) and isinstance(proposal.get("method_family"), str)
    ]


def hypothesis_parent_refs(card) -> list[dict[str, Any]]:
    parents = []
    for proposal in hypothesis_proposals(card):
        parent = proposal.get("execution_parent_ref") if isinstance(proposal, dict) else None
        if parent is not None and parent not in parents:
            parents.append(parent)
    return parents


def hypothesis_record_type(row: dict[str, Any]):
    """Select the current plain or alias-provenance proposal representation."""
    record_type = AliasedHypothesisCard if "reference_origin" in row else HypothesisCard
    unknown = set(row) - {item.name for item in fields(record_type)}
    if unknown:
        raise ValueError(f"Unexpected hypothesis fields: {sorted(unknown)}")
    hypothesis_comparison_refs(row)
    return record_type


def hypothesis_description(card) -> str:
    """The single proposal explanation, for typed rows and raw current JSON."""
    return _hypothesis_value(card, "description", "")


def hypothesis_matches_target(card, target_id: str, *,
                              archive_target_id: str | None = None) -> bool:
    if not archive_target_id:
        raise ValueError("Campaign-scoped hypothesis needs an explicit archive target")
    return archive_target_id == target_id


#: Prefix of every candidate ID (``<prefix><digest>``); IDs are opaque keys, never parsed.
CANDIDATE_ID_PREFIX = "candidate_"
#: Prefix of every launch ID (``<prefix><tick_id>:<candidate_id>``); IDs are opaque keys, never parsed.
LAUNCH_ID_PREFIX = "dispatch:"


@dataclass(frozen=True)
class ActionCandidate:
    candidate_id: str
    hypothesis_refs: list[RecordRef]
    # Concrete execution parent: only set when the worker must consume an
    # existing ResultRecord structure (refilter / redesign families).
    parent_result_id: str | None
    method_family: str
    config_delta: dict[str, Any]
    # Role of refilter-like candidates. None for non-refilter families.
    # For structure_refilter, canonical_score_conversion is deterministic
    # system scoring after a diagnostic generator; parent_model_refold is an
    # intentional E/R/E action on an existing parent.
    refilter_role: RefilterRole | None = None
    intent_contract: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.hypothesis_refs, list) or any(
            not isinstance(ref, RecordRef) or ref.kind != "hypothesis"
            for ref in self.hypothesis_refs
        ):
            raise ValueError("hypothesis_refs must be a list of exact hypothesis RecordRef values")


# ---------------------------------------------------------------------------
# LLM outputs (planner / supervisor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannerOutput:
    valid: bool
    abstain: bool
    fail_reason: str | None
    cards: list[HypothesisCard]
    rationale: str
    raw_text: str
    usage: dict[str, Any]
    assessment_updates: list[dict[str, Any]] = field(default_factory=list)
    state_label: StateLabel | None = None


@dataclass(frozen=True)
class CandidateDecision:
    candidate_id: str
    mode: ModeName
    # CandidateDecision.evidence_refs: evidence supporting this Supervisor review.
    evidence_refs: list[str]
    # Overall priority assigned by the Supervisor.
    global_rank: int | None = None
    reasoning_trace: str = ""
    # Native resource cap for a controller-selected start from this ranking.
    startup_grant: dict[str, float] | None = None


@dataclass(frozen=True)
class SupervisorOutput:
    valid: bool
    abstain: bool
    fail_reason: str | None
    mode_mixture: dict[str, float]
    candidate_decisions: list[CandidateDecision]
    rationale: str
    raw_text: str
    usage: dict[str, Any]
    actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SupervisorDecision:
    tick_id: str
    mode_mixture: dict[str, float]
    candidate_decisions: list[CandidateDecision]
    clamps_applied: list[str]
    fallback_used: bool
    rationale: str
    # Compact Selector audit trail, informational only: forensics use it to explain
    # proposed -> selected -> started mismatches. No prompt reads it.
    selector_debug: dict[str, Any] = field(default_factory=dict)
    # Retired diagnostic selector context; no prompt ever carried it. New records keep it
    # empty; the field stays so that older archives still load.
    selector_context: dict[str, Any] = field(default_factory=dict)
    # Proposed action rejected atomically; never an approval or execution receipt.
    transaction_rejection: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _CallIdentity:
    call_id: str
    tick_id: str
    role: Literal["planner", "supervisor", "critic"]
    model: str
    model_digest: str | None
    prompt_hash: str


@dataclass(frozen=True)
class _CallFields:
    latency_s: float
    # None: the provider returned no usage (for example a call cut at the planning deadline).
    tokens_in: int | None
    tokens_out: int | None
    # Normalized call/parse outcome. Valid abstentions retain ok status.
    parse_status: Literal[
        "ok", "parse_fail", "schema_fail", "timeout",
        "call_error", "no_hypotheses_or_candidates",
    ]
    abstain: bool
    fallback_triggered: bool
    # Full producer-side failure/repair detail. parse_status intentionally stays
    # coarse for aggregation; this field keeps the actionable validator suffix
    # such as "schema_fail:card[0]:unknown_evidence_refs:[x]".
    fail_reason: str | None = None
    # Advisory Critic flags; empty for Planner and Supervisor calls.
    critic_flags: list[str] = field(default_factory=list)
    # Compact prompt audit snapshot. We intentionally do not archive full
    # prompts because they are tens of thousands of tokens per tick; this bounded
    # dict stores the decision-critical headers needed for replay and inspection.
    prompt_audit: dict[str, Any] = field(default_factory=dict)
    provider_usage: dict[str, Any] = field(default_factory=dict)
    response_text: str = ""


@dataclass(frozen=True)
class LLMCallRecord(_CallFields, _CallIdentity):
    pass


# ---------------------------------------------------------------------------
# Launch + route + panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LaunchDecision:
    """System selection record; identifiers have separate owners.

    IDs are opaque within the campaign archive. A later dispatch links this
    selection through launch_id; its own tick_id can differ from this one.
    Status records selection or rejection, independently of worker start.
    """
    launch_id: str  # Identity of this LaunchDecision, referenced by DispatchRecord.launch_id.
    tick_id: str  # Selection round, not the worker's later dispatch round.
    candidate_id: str  # Reference to ActionCandidate.candidate_id, not a launch identity.
    status: Literal["selected", "rejected"]
    mode: str | None  # Recorded selection classification; None for a selection without one.
    system_reason: str | None  # Independent system explanation; ordinary Supervisor reasoning stays with its review.

    def __post_init__(self) -> None:
        if self.mode is not None and not isinstance(self.mode, str):
            raise ValueError("LaunchDecision.mode must be a string or None")
        if self.system_reason is not None and not isinstance(self.system_reason, str):
            raise ValueError("LaunchDecision.system_reason must be a string or None")


def launch_mode(launch: Any) -> Any:
    """Read the recorded selection classification without inference."""
    mode = launch.get("mode") if isinstance(launch, dict) else getattr(launch, "mode", None)
    if mode is not None and not isinstance(mode, str):
        raise ValueError("LaunchDecision.mode must be a string or None")
    return mode


def launch_recorded_reason(launch: Any) -> Any:
    """The system's selection-stage explanation, not Supervisor reasoning."""
    return (launch.get("system_reason") if isinstance(launch, dict)
            else getattr(launch, "system_reason", None))


def launch_status_is_selected(status: str | None) -> bool:
    return status == "selected"


@dataclass(frozen=True)
class WorkerProcessIdentity:
    """Recorded worker identity; current isolated groups use pgid == pid."""

    pid: int | None = None
    start_ticks: int | None = None
    host: str | None = None
    slurm_job_id: str | None = None

    def __post_init__(self):
        for name in ("pid", "start_ticks"):
            value = getattr(self, name)
            if value is not None and type(value) is not int:
                raise TypeError(f"worker_process.{name} must be an integer or null")
        for name in ("host", "slurm_job_id"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"worker_process.{name} must be a string or null")


@dataclass(frozen=True)
class _DispatchFields:
    dispatch_id: str
    tick_id: str  # Actual dispatch round; not necessarily LaunchDecision.tick_id.
    candidate_id: str  # Reference to the dispatched ActionCandidate.candidate_id.
    status: Literal["started", "dispatch_deferred", "dispatch_failed", "parse_failed"]
    launch_id: str | None = None  # Reference to LaunchDecision.launch_id, not candidate_id.
    worker_slot: str | None = None
    gpu_id: str | None = None
    output_dir: str | None = None
    parent_result_id: str | None = None
    parent_pdb_path: str | None = None
    method_family: str | None = None


@dataclass(frozen=True)
class _DispatchContextFields:
    # Timing and process metadata support restart recovery and worker accounting.
    # Unavailable observations remain null.
    worker_started_at: float | None = None
    progress_path: str | None = None
    progress_protocol_id: str | None = None
    worker_log_path: str | None = None
    target_chains_csv: str = ""
    binder_chain: str = ""


@dataclass(frozen=True)
class _DispatchProcessField:
    worker_process: WorkerProcessIdentity | None = None

    def __post_init__(self):
        if isinstance(self.worker_process, dict):
            WorkerProcessIdentity(**self.worker_process)
        elif self.worker_process is not None and not isinstance(self.worker_process, WorkerProcessIdentity):
            raise TypeError("worker_process must be an identity object or null")


@dataclass(frozen=True)
class _DispatchTail:
    attempt: int | None = 1
    system_reason: str = ""  # Actual execution-stage fact, separate from selection reasoning.


@dataclass(frozen=True)
class DispatchRecord(_DispatchTail, _DispatchProcessField, _DispatchContextFields, _DispatchFields):
    """Actual dispatch event, distinct from selection and final outcomes."""


@dataclass(frozen=True)
class RouteStageRecord:
    stage: str
    input_count: int
    converted_count: int
    failed_count: int
    score_files: int = 0
    near_miss: int = 0
    strict: int = 0
    calibrated_delta: float | None = None


@dataclass(frozen=True)
class RouteRecord:
    route_id: str
    origin_family: str
    origin_artifact_id: str
    parent_quality_stratum: ParentStratum
    runtime_bucket_id: str
    stages: list[RouteStageRecord]
    matched_control_route_ids: list[str]
    credit_status: CreditStatus
    stage_credit: dict[str, float]


@dataclass(frozen=True)
class PanelSelection:
    panel_id: str
    K: int
    selected_ids: list[str]
    pareto_audit: list[dict[str, Any]]
    diversity_bins: dict[str, int]
    hard_gate_failures: list[str]
    calibration_ref: str
    panel_value: float


def to_jsonable(rec: Any) -> Any:
    """Convert any dataclass record (including nested) to a JSON-serializable dict."""
    return _to_dict(rec)
