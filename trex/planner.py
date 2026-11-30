"""Planner calls, structured-output validation, and hypothesis materialization."""

from __future__ import annotations
from .evidence.counts import strict_per_su
from .evidence.diagnostic_summary import format_diagnostic_summary
from .schemas import AliasedHypothesisCard, hypothesis_record_type
from copy import deepcopy
from .prompt_resources import text as _prompt_text

import json
import os
import hashlib
import time
from dataclasses import dataclass, replace
from typing import Any

from .evidence_refs import EVIDENCE_REF_PREFIXES, evidence_ref_allowed
from .cross_campaign_memory import (
    cross_campaign_memory_evidence_refs,
    cross_campaign_memory_for_prompt,
)
from trex.llm import create_client
from .target_context import context_for_prompt, context_refs

from .evidence.counts import strict_per_su
from .schemas import HypothesisCard, PlannerOutput, EvidenceSummary
from .success_criteria import STRICT_SUCCESS


# ---------------------------------------------------------------------------
# Prompt + schema
# ---------------------------------------------------------------------------


MAX_PLANNER_CARDS = 4
# Every Planner reply carries at least one card; an empty or abstaining reply is rejected and asked again.
MIN_PLANNER_CARDS = 1


def planner_system_prompt(*, compact_output=False, campaign_context=None) -> str:
    """Use the current shared campaign output contract in every supported mode."""
    from . import campaign_contract, assessment_memory
    prompt = campaign_contract.system_prompt("planner", campaign_context=campaign_context)
    prompt += "\n" + _prompt_text("state.assessment")
    prompt += "\nReturn one campaign-level state_label in the same JSON response. Explain it briefly in the existing rationale, then propose grounded experiments."
    if compact_output:
        from .output_compaction import planner_prompt
        prompt = planner_prompt(prompt)
    if assessment_memory.enabled():
        prompt += assessment_memory.instruction()
    return prompt


# Runtime validation recognizes operator-installed registered adapters.


def _valid_action_families() -> set[str]:
    from .capability_registry import default_registry
    return set(default_registry().capabilities)


def build_evidence_for_prompt(evidence: EvidenceSummary) -> dict[str, Any]:
    """Build a compact EvidenceSummary view while retaining empty evidence collections.
    Empty collections distinguish unobserved families from omitted context.
    """
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    from .decision_context import evidence_view
    return evidence_view(evidence)


def _short_route_id(strategy_key: Any) -> str | None:
    if not strategy_key:
        return None
    raw = str(strategy_key)
    return "route::" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def route_evidence_refs_for_validation(evidence: EvidenceSummary) -> set[str]:
    """Evidence refs exposed through compact route/strategy prompt rows.

    `build_evidence_for_prompt()` replaces verbose route strategy keys with
    short `route::<hash>` IDs to keep prompts under context limits. The schema
    validator must accept exactly those prompt-visible IDs; otherwise a
    correctly grounded LLM citation is rejected as `unknown_evidence_refs`,
    forcing a fallback Selector path.
    """
    refs: set[str] = set()

    def _get(row: Any, key: str, default: Any = None) -> Any:
        if isinstance(row, dict):
            return row.get(key, default)
        return getattr(row, key, default)

    def _add_strategy_key(value: Any) -> None:
        if not value:
            return
        raw = str(value)
        refs.add(raw)
        suffix = raw.rsplit("#", 1)[-1] if "#" in raw else ""
        if suffix and suffix.replace("_", "").replace("-", "").isalnum():
            refs.add("route::" + suffix)
        short = _short_route_id(raw)
        if short:
            refs.add(short)

    refs.update((getattr(evidence, "independent_evaluations", {}) or {}).get("evidence_refs", []))
    for row in getattr(evidence, "route_values", None) or []:
        _add_strategy_key(_get(row, "strategy_key"))
        _add_strategy_key(_get(row, "parent_strategy_key"))
        route_id = _get(row, "route_id")
        if route_id:
            refs.add(str(route_id))
        for rid in (_get(row, "evidence_refs", []) or []):
            if rid:
                refs.add(str(rid))

        feedback = _get(row, "feedback") or {}
        for key in ("representative_failure_ids", "representative_near_miss_ids"):
            for rid in (feedback.get(key, []) or []):
                if rid:
                    refs.add(str(rid))

    return refs


def _route_value_safe_record_allowed(row: dict[str, Any]) -> bool:
    route_role = str(row.get("route_role") or "")
    try:
        canonical_refilter_gpu_h = float(row.get("canonical_refilter_gpu_h") or 0.0)
    except (TypeError, ValueError):
        canonical_refilter_gpu_h = 0.0
    return canonical_refilter_gpu_h <= 0.0 and "score_conversion" not in route_role


def _route_value_rate_signal(row: dict[str, Any], *, target_dry_gpu_h: float=0.0) -> tuple[Any, str, Any]:
    """Prompt ranking rate, its source, and lifetime memory.

    Lifetime route SU/GPU-h is useful memory, but it is not current exploit
    evidence. Keep it separate so prompt tables cannot present old value as a
    recent route winner.
    """
    lifetime = row.get('new_su_per_route_gpu_h')
    value = row.get('gpu_recent_new_su_per_route_gpu_h')
    if value is not None:
        return (value, 'gpu_recent', lifetime)
    value = row.get('medium_recent_new_su_per_route_gpu_h')
    if value is not None:
        return (value, 'medium_recent', lifetime)
    record_recent_rate = row.get('record_recent_new_su_per_route_gpu_h', None)
    if record_recent_rate is not None and _route_value_safe_record_allowed(row) and (target_dry_gpu_h < 12.0):
        return (record_recent_rate, 'record_recent', lifetime)
    return (None, 'lifetime_memory', lifetime)


def _route_value_decision_rate(row: dict[str, Any], *, target_dry_gpu_h: float = 0.0) -> Any:
    return _route_value_rate_signal(row, target_dry_gpu_h=target_dry_gpu_h)[0]


def _route_value_recent_su_for_ranking(row: dict[str, Any], *, target_dry_gpu_h: float=0.0) -> float:
    values = [float(row.get('new_su_recent_gpu') or 0.0), float(row.get('medium_recent_new_su') or 0.0)]
    if _route_value_safe_record_allowed(row) and target_dry_gpu_h < 12.0:
        values.append(float(row.get('record_recent_new_su', None) or 0.0))
    return max(values)


def evidence_tldr(ev: EvidenceSummary) -> str:
    """Summarize decision-relevant evidence with units at the start of the prompt."""
    from collections import Counter
    p: list[str] = []
    p.append(f"run_SU={ev.run_su_count}(+{ev.run_su_count_delta} recent)")
    p.append(f"raw_strict={ev.strict_count}")
    ratio = strict_per_su(ev.strict_count, ev.run_su_count)
    if ratio is not None:
        p.append(f"strict_per_SU_total={ratio:.3g}")
    # Report observed concentration with its actual denominator. A scheduling
    # threshold is not evidence that a small population has scientifically collapsed.
    _tbs = getattr(ev, "top_bin_share", None)
    _sstbs = getattr(ev, "strict_su_top_bin_share", None)
    if _tbs is not None or _sstbs is not None:
        _bp: list[str] = []
        if _tbs is not None:
            _n = getattr(ev, "top_bin_sample_count", None)
            _bp.append(f"top_bin_share(live,all)={_tbs:.2f}(n={_n if _n is not None else 'unknown'} binned records)")
        if _sstbs is not None:
            _n = getattr(ev, "strict_su_sample_count", None)
            _bp.append(f"strict_su_top_bin_share(live,strict_records)={_sstbs:.2f}(n={_n if _n is not None else 'unknown'} binned strict records)")
        p.append("basin=" + " ".join(_bp) + "; observed concentration only; small/unknown n cannot establish collapse; records may share job/lineage")
    # Headline = the LIVE OBJECTIVE: SU per worker-wall GPU-h. Completed
    # worker-GPU windows remain route-attribution feedback; charged is audit-only
    # and intentionally not surfaced in the TL;DR.
    wall_obj = getattr(ev, "run_su_per_allocated_worker_gpu_h_total", None)
    if wall_obj is not None:
        p.append(f"SU/allocated-worker-GPUh_total={wall_obj:.3g}")
    hwm_obj = getattr(ev, "run_su_hwm_per_allocated_worker_gpu_h_total", None)
    hwm_delta = getattr(ev, "run_su_hwm_delta", None)
    if hwm_obj is not None:
        p.append(f"SU_HWM/allocated-worker-GPUh_total={hwm_obj:.3g}(+{hwm_delta or 0} HWM recent)")
    if ev.su_per_gpu_h_recent is not None:
        p.append(f"route_feedback_SU/recorded-GPUh_recent={ev.su_per_gpu_h_recent:.3g}")
    obj_total = getattr(ev, "run_su_per_recorded_gpu_h_total", None)
    if obj_total is not None:
        p.append(f"route_feedback_SU/recorded-GPUh_total={obj_total:.3g}")
    gph_dry = getattr(ev, "gpu_h_since_last_su", None)
    if gph_dry is not None and gph_dry > 0:
        t_dry = getattr(ev, "ticks_since_last_su", None)
        p.append(
            f"dry_since_last_SU={gph_dry:.3g}worker-GPUh"
            + (f"/{t_dry}ticks" if t_dry else "")
        )
    er = getattr(ev, "execution_realization", {}) or {}
    er_by_family = er.get("by_family", {}) if isinstance(er, dict) else {}
    if isinstance(er_by_family, dict):
        gaps: list[str] = []
        for fam, row in er_by_family.items():
            if not isinstance(row, dict):
                continue
            try:
                selected = int(row.get("selected", 0) or 0)
                started = int(row.get("started", 0) or 0)
                deferred = int(row.get("dispatch_deferred", 0) or 0)
                pending = int(row.get("selected_not_started", 0) or 0)
            except (TypeError, ValueError):
                continue
            if selected >= 2 and selected - started >= 2 and started / max(1, selected) <= 0.50:
                extra = f",cap_deferred={deferred}" if deferred else ""
                gaps.append(
                    f"{fam}:selected={selected},started={started},pending={pending}{extra}"
                )
        if gaps:
            p.append("execution_gap_selected_not_started=" + ";".join(sorted(gaps)[:3]))
    from .design_examples import LIFETIME_BEST, LIFETIME_NEAR_MISS, selected_designs, lifetime_designs
    blockers = Counter(
        e.diagnostic_blocking_axis for e in lifetime_designs(ev.design_examples)
        if e.diagnostic_blocking_axis
    )
    if blockers:
        ax, n = blockers.most_common(1)[0]
        p.append(f"top_diagnostic_blocker={ax}(x{n} designs)")
    p.append("diagnostic_summary=" + format_diagnostic_summary(ev.diagnostic_metric_stats))
    # Appendix-I.4-style trigger, target-agnostic: interface placement is good
    # enough (iPAE passes) but fold confidence fails (pLDDT fails). Surface this
    # early so the Planner can choose pLDDT-aware MCTS/hallucination without
    # relying on target identity.
    hard_i4_n = 0
    for jp in ev.joint_patterns or []:
        if jp.axes == ("pLDDT", "iPAE") and jp.pattern == "A_fail_B_pass":
            hard_i4_n += int(jp.count)
    if hard_i4_n > 0:
        p.append(f"hard_target_signal=pLDDT_fail/iPAE_pass(x{hard_i4_n})")
    best = next(iter(selected_designs(ev.design_examples, LIFETIME_BEST)), None)
    near = next(iter(selected_designs(ev.design_examples, LIFETIME_NEAR_MISS)), None)
    if best is not None:
        p.append(f"best_design={best.result_id}")
    if near is not None:
        nb = f"/blocked_on:{near.dominant_deficit_axis}" if near.dominant_deficit_axis else ""
        p.append(f"nearest_miss={near.result_id}{nb}")
    if ev.remaining_wall_h is not None:
        p.append(f"remaining_wall_h={ev.remaining_wall_h:.1f}")
    head = "TLDR (units: pLDDT 0-100; iPAE PAE/31 A (can exceed 1); ipTM/ipsae 0-1; binder_pLDDT_avg 0-1; "\
           "interface_dG REU; buried_sasa A^2; hotspot_rmsd A): "\
           + " | ".join(p)
    # Expose observed outcomes of attempts to improve blocking measurements.
    outcomes = getattr(ev, "diagnosis_outcomes", None)
    if outcomes:
        from .diagnosis_outcome import format_diagnosis_outcomes_tldr
        line = format_diagnosis_outcomes_tldr(outcomes)
        if line:
            head += "\n" + line
    # Surface the refold-probe answer so a structure-limited parent gets
    # REGENERATED/redesigned (which can mint SU) rather than refolded again.
    rp = getattr(ev, "refold_probe_outcomes", None)
    if rp and rp.get("probed"):
        sl = rp.get("structure_limited", 0)
        cl = rp.get("confirmed_limited", 0)
        ex = rp.get("example_parent_ids") or []
        seg = (
            f"refold_probe: {rp['probed']} probed | structure_limited={sl} "
            f"(sequence OK, backbone limited -> REGENERATE/proteinmpnn_redesign "
            f"these parents to mint SU; refold cannot) | confirmed_limited={cl} "
            f"(design itself bad -> pivot family/seed)"
        )
        if ex:
            seg += " | structure_limited_parents=" + ",".join(ex)
        head += "\n" + seg
    # Surface recorded nonproductive routes alongside the detailed evidence.
    def _mh(h, k, d=0):
        v = h.get(k, d) if isinstance(h, dict) else getattr(h, k, d)
        return d if v is None else v
    dead: list[str] = []
    stale: list[str] = []
    active_near: list[str] = []
    for fam, h in (getattr(ev, "family_signals", {}) or {}).items():
        gpu_h = float(_mh(h, "cumulative_gpu_h", 0.0) or 0.0)
        strict = int(_mh(h, "strict_yield_su", 0) or 0)
        chained = int(_mh(h, "chained_strict_yield_su", 0) or 0)
        near = int(_mh(h, "near_miss_yield", 0) or 0)
        recent_near = int(_mh(h, "near_miss_yield_recent", 0) or 0)
        recent_su = float(_mh(h, "su_per_gpu_h_recent", 0.0) or 0.0)
        recent_chain = float(_mh(h, "chained_su_per_gpu_h_recent", 0.0) or 0.0)
        timeouts = int(_mh(h, "timeouts", 0) or 0)
        recent_signal = recent_su > 0.0 or recent_chain > 0.0 or recent_near > 0
        if gpu_h >= 1.5 and strict == 0 and chained == 0 and near == 0 and not recent_signal:
            dead.append(f"{fam}={gpu_h:.1f}GPU-h/0SU/0near/{timeouts}timeouts")
        elif gpu_h >= 3.0 and strict == 0 and chained == 0 and near > 0:
            msg = f"{fam}={gpu_h:.1f}GPU-h/0SU/{near}near(recent={recent_near})"
            if recent_signal:
                active_near.append(msg)
            else:
                stale.append(msg)
    route_rows = [r for r in (getattr(ev, "route_values", None) or [])
                  if getattr(r, "scope", None) == "route"
                  and getattr(r, "status", None) in {"promote", "awaiting_score_conversion", "healthy", "diversify", "defer", "collapse_risk"}]
    if route_rows:
        def _rv_rate(r):
            row = r if isinstance(r, dict) else getattr(r, "__dict__", {})
            if isinstance(row, dict):
                return _route_value_decision_rate(row, target_dry_gpu_h=float(getattr(ev, "gpu_h_since_last_su", 0.0) or 0.0)) or 0.0
            return 0.0

        def _rv_recent_su(r):
            row = r if isinstance(r, dict) else getattr(r, "__dict__", {})
            if isinstance(row, dict):
                return _route_value_recent_su_for_ranking(row, target_dry_gpu_h=float(getattr(ev, "gpu_h_since_last_su", 0.0) or 0.0))
            return 0.0

        def _rv_priority(r):
            rate = float(_rv_rate(r) or 0.0)
            recent_su = _rv_recent_su(r)
            return (
                0 if recent_su > 0.0 and rate > 0.0 else 1,
                {"promote": 0, "awaiting_score_conversion": 1, "healthy": 2, "diversify": 3, "defer": 4, "collapse_risk": 5}.get(getattr(r, "status", ""), 9),
                -rate,
                -recent_su,
                -float(getattr(r, "route_gpu_h", 0.0) or 0.0),
            )

        bits = []
        for r in sorted(route_rows, key=_rv_priority)[:6]:
            bits.append(
                f"{getattr(r, 'status', '?')}/{getattr(r, 'marginal_status', 'observed')}:{getattr(r, 'strategy_key', '?')}"
                f" role={getattr(r, 'route_role', None) or getattr(r, 'refilter_role', None) or 'route'}"
                f" SU={getattr(r, 'new_su', 0)}(+{_rv_recent_su(r):.3g})"
                f" rate={_rv_rate(r):.3g}"
                f" gpu={float(getattr(r, 'route_gpu_h', 0.0) or 0.0):.2g}"
                f" pending_score={getattr(r, 'pending_score_conversion_count', 0)}"
                f" strict/SU={getattr(r, 'strict_per_su', None)}"
            )
        if bits:
            head += "\nROUTE VALUE / COST-NORMALIZED FEEDBACK: " + " | ".join(bits)


    cost_bits: list[str] = []
    if dead:
        cost_bits.append(
            "dead lanes; do NOT repeat without material config/parent/family change: "
            + " | ".join(dead)
        )
    if stale:
        cost_bits.append(
            "stale near-miss lanes; do not keep sampling unchanged, rescue the named blocker or pivot: "
            + " | ".join(stale)
        )
    if active_near:
        cost_bits.append(
            "active near-miss lanes; not strict success yet, use blocker-matched rescue/redesign: "
            + " | ".join(active_near)
        )
    if cost_bits:
        head += "\nNEGATIVE EVIDENCE / COST FEEDBACK: " + " || ".join(cost_bits)
    return head


# The tick builds the Planner payload for its call record just before the call, which
# builds the same payload from the same objects. The tick hands its payload to that one
# call (``hand_off_user_prompt``); any other build computes afresh.
_HANDED_OFF_USER_PROMPT: list = []


def _user_prompt_key(active_hypotheses, seed_action_families, available_families):
    return (list(active_hypotheses or []), list(seed_action_families or []), list(available_families or []))


def hand_off_user_prompt(payload: str, evidence: EvidenceSummary, active_hypotheses, seed_action_families,
                         available_families=None) -> None:
    _HANDED_OFF_USER_PROMPT[:] = [(evidence, _user_prompt_key(active_hypotheses, seed_action_families,
                                                              available_families), payload)]


def _take_user_prompt(evidence, active_hypotheses, seed_action_families, available_families):
    if not _HANDED_OFF_USER_PROMPT:
        return None
    (handed_evidence, key, payload) = _HANDED_OFF_USER_PROMPT.pop()
    if handed_evidence is evidence and key == _user_prompt_key(active_hypotheses, seed_action_families,
                                                                available_families):
        return payload
    return None


def build_user_prompt(evidence: EvidenceSummary, active_hypotheses: list[dict[str, Any]],
    seed_action_families: list[str], *, available_families: list[str] | None = None,
    recent_critic_flags: list[str] | None = None) -> str:
    from . import campaign_contract
    from .decision_context import active_hypothesis_view
    context = campaign_contract.prompt_context(evidence)
    active = active_hypothesis_view(active_hypotheses, campaign_contract.shared_context(evidence))
    return json.dumps({**campaign_contract.historical_memory_context(),
        "evidence": build_evidence_for_prompt(evidence), "active_hypotheses": active,
        "task_context": context, "available_families_this_cluster": [family for family, cap
            in context["methods"].items() if isinstance(cap, dict) and cap.get("executable")]},
        sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Validation + parsing
# ---------------------------------------------------------------------------


def deferred_cards_reason(assessment: dict) -> str:
    """Why every card was set aside: the cited rows' required components were not in the view."""
    parts = []
    for proposal in (assessment.get("proposals") or [])[:4]:
        name = str(proposal.get("proposal", ""))
        if proposal.get("eligible") or not name.startswith("cards:"):
            continue
        missing = [_missing_row_hint(m) for m in (proposal.get("missing") or [])[:3]]
        parts.append(f"card[{name.split(':', 1)[1]}] needs " + "; ".join(missing))
    reason = assessment.get("reason")
    return ("cards_deferred: every card cites rows whose required components were not in this view"
            + (f" ({reason})" if reason else "") + ". " + " | ".join(parts)
            + ". Look them up as stated, or cite rows shown with these components.")


def _missing_row_hint(missing: dict) -> str:
    """The lookup that returns a row's missing components. needs_context_refs returns the
    original row (its metrics); the parents scope returns the scoped components
    (scope, advisory, requested_interpretation, execution_history) and history_coverage."""
    ref = missing.get("ref") or {}
    components = list(missing.get("components") or [])
    if set(components) <= {"metrics"}:
        lookup = "needs_context_refs [this ref]"
    else:
        # A complete scope request: context_discovery.validate needs all four fields.
        request = json.dumps([{"collection": "parents", "where": {"local_id": ref.get("local_id")},
                               "offset": 0, "limit": 1}])
        lookup = f"needs_context_scopes {request}"
    return f"{ref.get('kind')} {ref.get('local_id')}: {', '.join(components)} -> look up with {lookup}"


def _extract_json(text: str) -> dict | None:
    """Read a validated outer response; malformed wrappers cannot promote inner JSON."""
    return _select_response_object(text)[0]


def _select_response_object(text: str) -> tuple[dict | None, dict | None]:
    from .llm.response_objects import select
    return select(text, role="planner", validate=_validate_schema)


def _allowed_evidence_refs(
    evidence: EvidenceSummary,
    active_hypotheses: list[dict[str, Any]],
) -> set[str]:
    refs = {evidence.tick_id, "EvidenceSummary", "evidence", "summary"}
    refs.add(f"tick_{evidence.tick_id}")
    refs.update(EVIDENCE_REF_PREFIXES)
    refs.update(cross_campaign_memory_evidence_refs())
    refs.update(context_refs(evidence.target_id))
    if evidence.task_context:
        from .identity import RecordRef
        refs.update(RecordRef(**r).key for r in evidence.task_context["detail_refs"])
        refs.add("task_context")
    refs.update(route_evidence_refs_for_validation(evidence))
    # Keep the validator synchronized with the exact top-level evidence payload
    # shown to the LLM. This includes scalar fields such as duplicate_fraction,
    # top_bin_share, su_per_gpu_h_recent, recent_allocated_worker_gpu_h, and dedup_trust
    # after build_evidence_for_prompt's compaction/renaming.
    refs.update(str(k) for k in build_evidence_for_prompt(evidence).keys())
    for h in active_hypotheses or []:
        hid = h.get("hypothesis_id")
        if hid:
            refs.add(str(hid))
        refs.update(str(x) for x in (h.get("evidence_refs") or []) if str(x))
    from .design_examples import design_evidence_ids
    refs.update(design_evidence_ids(evidence.design_examples))
    for item in evidence.recent_ticks_history or []:
        if isinstance(item, dict) and item.get("tick_id"):
            refs.add(str(item["tick_id"]))
    return refs


def _evidence_ref_allowed(ref: Any, allowed_refs: set[str]) -> bool:
    return evidence_ref_allowed(ref, allowed_refs)


def _validate_schema(obj: dict, *, allowed_evidence_refs: set[str] | None = None) -> tuple[bool, str]:
    """Reject malformed model data without letting it interrupt worker supervision."""
    try:
        return _validate_schema_impl(obj, allowed_evidence_refs=allowed_evidence_refs)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        return False, f"malformed_schema:{type(exc).__name__}"


def _card_header_errors(card: dict, allowed_evidence_refs: set[str] | None=None):
    """Existing independent shape checks; acceptance consumes only the first error."""
    narrative_key = 'description'
    required = ['evidence_refs', narrative_key, 'proposals']
    for key in required:
        if key not in card:
            yield f'missing:{key}'
    if not isinstance(card.get('description'), str) or not card['description'].strip():
        yield 'description_not_string'
    if 'evidence_refs' in card:
        refs = card['evidence_refs']
        if not isinstance(refs, list) or not refs:
            yield 'evidence_refs_empty'
        elif any((not isinstance(ref, str) or not ref.strip() for ref in refs)):
            yield 'bad_evidence_ref_type'
        elif allowed_evidence_refs is not None:
            bad_refs = [str(ref) for ref in refs if not _evidence_ref_allowed(ref, allowed_evidence_refs)]
            if bad_refs:
                yield f'unknown_evidence_refs:{bad_refs[:3]}'


def _validate_schema_with_feedback(obj: dict, *, allowed_evidence_refs=None) -> tuple[bool, str]:
    """Keep acceptance exact; enrich a rejected singleton's existing repair message.

    No model fields are filled, no additional invocation is authorized, and
    dependent scientific checks are not guessed after an earlier failure.
    """
    ok, reason = _validate_schema(obj, allowed_evidence_refs=allowed_evidence_refs)
    cards = obj.get("cards") if isinstance(obj, dict) else None
    if (ok or not reason.startswith("card[0]:") or not isinstance(cards, list)
            or len(cards) != 1 or not isinstance(cards[0], dict)):
        return ok, reason
    try:
        errors = list(_card_header_errors(cards[0], allowed_evidence_refs))
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return ok, reason  # A diagnostic must never change isolation or acceptance.
    primary = reason.removeprefix("card[0]:")
    additional = list(dict.fromkeys(error for error in errors if error != primary))
    return ok, reason + ("; also:" + ";".join(additional) if additional else "")


def _validate_schema_impl(obj: dict, *, allowed_evidence_refs: set[str] | None=None) -> tuple[bool, str]:
    """Validate the Planner response without a runtime jsonschema dependency."""
    if 'needs_context_refs' in obj or 'needs_context_pages' in obj:
        return (False, 'context_request_requires_bounded_lookup_not_card_repair')
    valid_families = _valid_action_families()
    for k in ('abstain', 'cards'):
        if k not in obj:
            return (False, f'missing_top:{k}')
    if not isinstance(obj['abstain'], bool):
        return (False, 'abstain_not_bool')
    if not isinstance(obj['cards'], list):
        return (False, 'cards_not_list')
    if 'rationale' in obj and (not isinstance(obj['rationale'], str)):
        return (False, 'rationale_not_string')
    if obj['abstain']:
        return (False, f'abstain_not_allowed: propose {MIN_PLANNER_CARDS}-{MAX_PLANNER_CARDS} cards')
    if len(obj['cards']) < MIN_PLANNER_CARDS:
        return (False, f'no_cards: propose {MIN_PLANNER_CARDS}-{MAX_PLANNER_CARDS} cards')
    if len(obj['cards']) > MAX_PLANNER_CARDS:
        return (False, f"too_many_cards:{len(obj['cards'])}")
    for (i, card) in enumerate(obj['cards']):
        if not isinstance(card, dict):
            return (False, f'card[{i}]:not_object')
        from . import campaign_contract
        try:
            campaign_contract.validate_intent(card)
        except (ValueError, TypeError, KeyError) as exc:
            return (False, f'card[{i}]:intent:{exc}')
        for reason in _card_header_errors(card, allowed_evidence_refs):
            return (False, f'card[{i}]:{reason}')
        families = [p['method_family'] for p in card['proposals']]
        if not families and not campaign_contract.observation_only(card):
            observations = card.get("requested_observations") or []
            if any(o.get("input_role") == "generated_descendants" for o in observations):
                detail = ("generated_descendants requires a generation proposal on this card. "
                          "To evaluate existing results, cite each shown input_ref instead.")
            else:
                detail = ("Supply a method proposal or request an observation of a shown input_ref "
                          "with evidence_acquisition or mechanism_test intent.")
            return False, f"card[{i}]:action_families_empty: {detail}"
        for af in families:
            if not isinstance(af, str):
                return (False, f'card[{i}]:bad_family_type')
            if af not in valid_families:
                return (False, f'card[{i}]:bad_family:{af}')
    return (True, '')


def _repair_planner_schema_drift(obj: dict, *, allowed_evidence_refs: set[str] | None) -> tuple[dict, list[str]]:
    """Preserve model-authored fields; schema validation owns missing or invalid data."""
    from . import campaign_contract
    return (obj, [])


def _card_description(card: dict) -> str:
    hypothesis_record_type(card)
    return card["description"]


def _card_comparisons(card: dict) -> list[dict]:
    from .campaign_contract import primary_comparison_ref
    primary_comparison_ref({**card, "comparison_refs": card.get("comparison_refs", [])})
    return deepcopy(card.get("comparison_refs", []))


def _materialize_cards(obj: dict, *, target_id: str, tick_id: int, attempt: int = 0) -> list[HypothesisCard]:
    """Materialize the validated current source cards."""
    prefix = f"hyp_{tick_id:04d}_" + (f"r{attempt}_" if attempt else "")
    out = []
    for i, card in enumerate(obj.get("cards", [])):
        card_type = AliasedHypothesisCard if card.get("reference_origin") else HypothesisCard
        metadata = {"reference_origin": card["reference_origin"]} if card.get("reference_origin") else {}
        out.append(card_type(hypothesis_id=f"{prefix}{i:02d}", tick_created=tick_id,
            description=_card_description(card), evidence_refs=list(card["evidence_refs"]),
            proposals=deepcopy(card["proposals"]), comparison_refs=_card_comparisons(card),
            **{key: card[key] for key in ("intent", "requested_observations") if key in card}, **metadata))
    return out


def _filter_cards_to_available(cards: list[HypothesisCard], available_families: set[str]) -> list[HypothesisCard]:
    """Return the cards unchanged; unavailable methods are reported by Build, not here."""
    return cards


# ---------------------------------------------------------------------------
# structural_campaign: format normalization and card-local citations
# ---------------------------------------------------------------------------


def _a5x_rules() -> bool:
    from .decision_rule_profiles import a5x_decision_rules
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    return a5x_decision_rules()


def _disallowed_card_refs(obj, allowed_refs) -> bool:
    """A card citation string the shared validator rejects although no input path was flagged."""
    cards = obj.get("cards") if isinstance(obj, dict) else None
    return any(isinstance(card, dict) and isinstance(card.get("evidence_refs"), list)
               and any(isinstance(ref, str) and ref.strip() and not _evidence_ref_allowed(ref, allowed_refs)
                       for ref in card["evidence_refs"])
               for card in (cards if isinstance(cards, list) else []))


def _a5x_card_local_refs(obj: dict, user_payload: str, allowed_refs: set[str], *, drop_unresolved=True, source_expansions=()):
    """An unresolvable evidence_refs string is dropped from its card with a warning.

    A card keeping no valid evidence ref, or with an unresolvable typed ref or baseline ref
    (a comparison contract), is rejected alone. Returns (obj, invalid_outside_cards, drops,
    card_rejections, kept_original_indices).
    """
    from .campaign_contract import _jsonable
    from .evidence_refs import invalid_citation_code, normalize_input_references
    from .identity import digest
    outside = {k: v for k, v in obj.items() if k != "cards"} if isinstance(obj, dict) else {}
    _, _, invalid_outside = normalize_input_references(
        outside, user_payload, allowed_refs, source_expansions=source_expansions)
    cards = obj.get("cards") if isinstance(obj, dict) else None
    if invalid_outside or not isinstance(cards, list):
        return obj, list(invalid_outside) or ["cards_not_list"], [], [], None
    kept, drops, rejections, index_map = [], [], [], []
    for index, card in enumerate(cards):
        if not isinstance(card, dict) or not isinstance(card.get("evidence_refs"), list):
            kept.append(card)
            index_map.append(index)
            continue
        rest, _, invalid_rest = normalize_input_references(
            {k: v for k, v in card.items() if k != "evidence_refs"}, user_payload, allowed_refs,
            source_expansions=source_expansions)
        good, bad, typed_bad = [], [], []
        for ref in card["evidence_refs"]:
            fixed, _, invalid = normalize_input_references(
                {"evidence_refs": [ref]}, user_payload, allowed_refs, source_expansions=source_expansions)
            value = fixed["evidence_refs"][0] if fixed["evidence_refs"] else ref
            typed = isinstance(ref, dict) or (isinstance(ref, str) and ref.lstrip().startswith("{"))
            if invalid or not _evidence_ref_allowed(value, allowed_refs):
                (typed_bad if typed else bad).append(ref if isinstance(ref, str) else json.dumps(ref, sort_keys=True))
            else:
                good.append(value)
        codes = sorted({invalid_citation_code(ref) for ref in bad})  # diagnostics only, no rewriting
        reason = (f"unresolved_baseline_or_card_refs:{list(invalid_rest)[:3]}" if invalid_rest
                  else f"unresolved_typed_evidence_refs:{typed_bad[:3]}" if typed_bad
                  else f"unresolved_evidence_refs:{bad[:3]}" if bad and not drop_unresolved
                  else f"no_resolvable_evidence_refs:{bad[:3]}" if not good else None)
        if reason is not None:
            if codes and not invalid_rest and not typed_bad:
                reason += f" ({','.join(codes)})"
            rejections.append({"index": index, "reason": f"card[{index}]:{reason}",
                               "card_sha256": digest(card) if _jsonable(card) else None})
            continue
        if bad:
            # Each dropped string is recorded with its diagnostic reason.
            drops.append({"card_index": index, "dropped": bad[:8], "kept": len(good),
                          "reasons": [{"ref": ref, "code": invalid_citation_code(ref)} for ref in bad[:8]]})
        kept.append({**rest, "evidence_refs": good})
        index_map.append(index)
    return {**obj, "cards": kept}, [], drops, rejections, index_map


# ---------------------------------------------------------------------------
# Top-level call
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannerCallConfig:
    model: str = "claude-cli/claude-opus-5"
    base_url: str = ""  # Compatibility field; no endpoint is used.
    # Bound output length while allowing complete structured responses.
    max_tokens: int = 16384
    enable_thinking: bool = True
    effort: str | None = "medium"
    capture_thinking: bool = True
    timeout_s: float = 300.0
    max_retries: int = 1
    prompt_variant: str = "default"  # call_planner rejects any other value
    # Claude Code does not expose a sampling temperature.
    temperature: float | None = None


def call_planner(
    evidence: EvidenceSummary,
    active_hypotheses: list[dict[str, Any]] | None,
    seed_action_families: list[str] | None,
    *,
    tick_id_int: int,
    cfg: PlannerCallConfig | None = None,
    available_families: list[str] | None = None,
    recent_critic_flags: list[str] | None = None,
    context_resolver=None,
    shared_context=None,
    repair_context=None,
    attempt: int = 0,
) -> PlannerOutput:
    cfg = cfg or PlannerCallConfig()
    active_hypotheses = active_hypotheses or []
    seed_action_families = seed_action_families or []
    allowed_refs = _allowed_evidence_refs(evidence, active_hypotheses)
    # Bound LLM latency so model failures return control to worker supervision and
    # fallback.
    # The handed-off payload was built without critic flags.
    user_payload = _take_user_prompt(evidence, active_hypotheses, seed_action_families, available_families)
    if recent_critic_flags:
        user_payload = None
    if user_payload is None:
        user_payload = build_user_prompt(
            evidence,
            active_hypotheses,
            seed_action_families,
            available_families=available_families,
            recent_critic_flags=recent_critic_flags,
        )

    from .evidence_refs import lookup_sources
    lookup_context = shared_context if shared_context is not None else {}
    citation_input = user_payload

    def citation_sources():
        return lookup_sources(citation_input, lookup_context)

    # Resolve the system prompt for the configured variant.
    from .context_profiles import EXPLICIT_EXPLANATION, uses_explicit_explanation
    compact_output = uses_explicit_explanation((getattr(evidence, "task_context", None) or {}).get("output_profile"))
    base_system_prompt = planner_system_prompt(compact_output=compact_output,
        campaign_context=getattr(evidence, "task_context", None))
    declared_policy = getattr(evidence, 'resolved_evaluation_policy', None)
    if declared_policy is not None:
        # The prompt default clause must not contradict the frozen numerical gate.
        from .evaluation_policy import from_document, prompt_thresholds
        base_system_prompt = prompt_thresholds(base_system_prompt, from_document(declared_policy))
    from .campaign_profiles import goal_profile
    goal_profile()  # profile validation: raises on ``legacy`` or an unknown value
    if cfg.prompt_variant != "default":
        raise ValueError("Prompt variants cannot override the campaign profile")
    system_prompt = base_system_prompt

    started = time.time()
    input_audit = {}
    try:
        from .llm.lookup_dialogue import chat
        def complete_response(obj, payload):
            from .evidence_refs import prompt_reference_roots
            from .llm.response_objects import validate_in_input
            refs = allowed_refs | prompt_reference_roots(payload)
            return validate_in_input(obj, payload, refs,
                lambda candidate: _validate_schema(candidate, allowed_evidence_refs=refs),
                source_expansions=citation_sources())
        resp, user_payload = chat(evidence=evidence, user_payload=user_payload,
            system_prompt=system_prompt, cfg=cfg, create_client=create_client,
            parse_json=_extract_json, resolver=context_resolver, role="planner",
            repair_context=repair_context, shared_context=lookup_context, validate_response=complete_response)
        input_audit = resp.usage["input_artifact"]
    except Exception as exc:  # noqa: BLE001
        from .llm.call_outcome import call_failure_reason
        return PlannerOutput(
            valid=False,
            abstain=False,

            fail_reason=call_failure_reason(exc),
            cards=[],
            rationale="",
            raw_text="",
            usage={"input_artifact": input_audit, **(getattr(exc, "usage", {}) or {})},
        )

    resp.usage = {**(resp.usage or {}), "input_artifact": input_audit}
    raw = resp.text or ""
    from .llm.response_objects import selected_output
    obj = selected_output(raw, resp.usage, _extract_json)
    if obj is not None and "output_object_selection" not in resp.usage:
        selection = _select_response_object(raw)[1]
        if selection is not None:  # audit: which top-level object was the response
            resp.usage["output_object_selection"] = selection
    if obj is None:
        return PlannerOutput(
            valid=False,
            abstain=False,

            fail_reason="parse_fail",
            cards=[],
            rationale="",
            raw_text=raw,
            usage=resp.usage or {},
        )

    if "dependency_deferrals" in resp.usage:
        from .decision_dependencies import defer
        proposed = obj.get("cards") if isinstance(obj.get("cards"), list) else []
        obj = defer(obj, resp.usage["dependency_deferrals"])
        if proposed and not obj.get("cards"):
            # Every card was set aside for unseen row components; say so, not "no cards".
            return PlannerOutput(
                valid=False, abstain=False,
                fail_reason="schema_fail:" + deferred_cards_reason(resp.usage["dependency_deferrals"]),
                cards=[], rationale=str(obj.get("rationale", "")), raw_text=raw, usage=resp.usage or {},
            )
    # Advisory interpretations are validated separately before generic citation /
    # card parsing, so an invalid update cannot discard valid action proposals.
    from .assessment_memory import prepare as prepare_assessments
    obj = dict(obj)
    assessment_updates, assessment_rejections = prepare_assessments(
        obj.pop("assessment_updates", None), context=getattr(evidence, "task_context", None) or {},
        user_payload=user_payload, usage=resp.usage)
    if assessment_rejections:
        resp.usage["assessment_rejections"] = assessment_rejections
    if "reference_restored_output" not in resp.usage and isinstance(obj.get("cards"), list):
        owned = [i for i, c in enumerate(obj["cards"]) if isinstance(c, dict) and "reference_origin" in c]
        if owned:
            resp.usage["controller_owned_field_rejections"] = owned
            obj = {**obj, "cards": [c for i, c in enumerate(obj["cards"]) if i not in owned]}
    a5x = _a5x_rules()
    if compact_output:
        from .output_compaction import normalize_planner
        obj, normalization = normalize_planner(obj)
        resp.usage["output_normalization"] = normalization
        resp.usage["output_contract"] = {"profile": EXPLICIT_EXPLANATION, "model_choice_repairs_allowed": False,
                                          "scientific_policy_defaults_applied": [], "trace_storage": "exact"}
    from .evidence_refs import normalize_input_references, prompt_reference_roots
    allowed_refs.update(prompt_reference_roots(user_payload))
    original_obj = obj
    obj, ref_repairs, invalid_refs = normalize_input_references(
        obj, user_payload, allowed_refs, source_expansions=citation_sources())
    if ref_repairs:
        resp.usage = {**(resp.usage or {}), "evidence_reference_repairs": ref_repairs}
    ref_card_rejections, card_index_map = [], None
    if (a5x or compact_output) and (invalid_refs or _disallowed_card_refs(obj, allowed_refs)):
        # An invalid citation string is dropped from its card with its
        # recorded reason; a card left without a valid citation, or with an unresolved typed
        # or baseline ref, is rejected alone; never the whole output.
        obj, invalid_refs, ref_drops, ref_card_rejections, card_index_map = _a5x_card_local_refs(
            original_obj, user_payload, allowed_refs, source_expansions=citation_sources())
        if ref_drops:
            resp.usage = {**(resp.usage or {}), "evidence_reference_drops": ref_drops}
            print(f"  [planner] dropped unresolvable evidence_refs (card kept): {ref_drops[:2]}", flush=True)
    if invalid_refs:
        return PlannerOutput(
            valid=False, abstain=False,
            fail_reason=f"schema_fail:unresolved_input_evidence_refs:{invalid_refs[:3]}",
            cards=[], rationale="", raw_text=raw, usage=resp.usage or {},
        )
    ok, why = _validate_schema(obj, allowed_evidence_refs=allowed_refs)
    if not ok:
        try:
            repaired_obj, repairs = (obj, []) if compact_output else _repair_planner_schema_drift(
                obj, allowed_evidence_refs=allowed_refs)
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            repaired_obj, repairs = obj, []
        repaired_ok, repaired_why = _validate_schema(
            repaired_obj,
            allowed_evidence_refs=allowed_refs,
        )
        isolated = None
        if not repaired_ok:
            # One invalid card never discards the other valid cards.
            from .campaign_contract import isolate_cards
            isolated = isolate_cards(obj, lambda value: _validate_schema_with_feedback(
                value, allowed_evidence_refs=allowed_refs))
        if isolated is not None:
            repaired_obj, card_rejections = isolated
            repaired_ok, repairs = True, []
            if card_index_map is not None:  # report original card indices
                card_rejections = [{**r, "index": card_index_map[r["index"]],
                                    "reason": str(r["reason"]).replace(f"card[{r['index']}]",
                                                                       f"card[{card_index_map[r['index']]}]", 1)}
                                   for r in card_rejections]
            card_rejections = sorted([*ref_card_rejections, *card_rejections], key=lambda r: r["index"])
            resp.usage = {**(resp.usage or {}), "card_rejections": card_rejections}
        if not repaired_ok:
            if ref_card_rejections:
                # Cards dropped for their citations: the re-ask must name why, not only the card count.
                resp.usage = {**(resp.usage or {}), "card_rejections": ref_card_rejections}
                why = f"cards_rejected:{ref_card_rejections[0]['reason']}; {why}"
            return PlannerOutput(
                valid=False,
                abstain=False,

                fail_reason=f"schema_fail:{why}; repair_failed:{repaired_why}",
                cards=[],
                rationale=str(obj.get("rationale", "")),
                raw_text=raw,
                usage=resp.usage or {},
            )
        obj = repaired_obj
        repair_reason = ("cards_rejected:" if isolated is not None else "schema_repaired:") + why
        if repairs:
            repair_reason += "; " + ",".join(repairs[:8])
    elif ref_card_rejections:
        resp.usage = {**(resp.usage or {}), "card_rejections": ref_card_rejections}
        repair_reason = "cards_rejected:" + ref_card_rejections[0]["reason"]
    else:
        repair_reason = None
    from .evidence_refs import cited_strings, unverified_citations, wire_path_citations
    citations = cited_strings(obj.get("cards"))
    unverified = unverified_citations(citations, user_payload, allowed_refs)
    unverified.extend(row for row in wire_path_citations(citations, usage=resp.usage)
                      if row["status"] == "unverified")
    if unverified:
        resp.usage = {**(resp.usage or {}), "unverified_citations": unverified}

    try:
        cards = _materialize_cards(obj, target_id=evidence.target_id, tick_id=tick_id_int,
                                   attempt=attempt)
    except Exception as exc:  # noqa: BLE001
    # Malformed card fields must activate fallback rather than abort the planning cycle.
        return PlannerOutput(
            valid=False,
            abstain=False,

            fail_reason=f"materialize_fail:{type(exc).__name__}:{exc}",
            cards=[],
            rationale=str(obj.get("rationale", "")),
            raw_text=raw,
            usage=resp.usage or {},
        )
    # The static schema does not establish current backend availability.
    from .capability_registry import default_registry as _default_registry
    cards = _filter_cards_to_available(
        cards, set(available_families or _default_registry().feasible_families()))

    fail_reason = repair_reason
    if not cards:
        fail_reason = "empty_cards"

    from .state_assessment import parse_assessment
    assessment, assessment_error = parse_assessment(raw)
    if assessment_error:
        resp.usage = {**(resp.usage or {}), "state_assessment_error": assessment_error}
    return PlannerOutput(
        valid=True,
        abstain=False,

        fail_reason=fail_reason,
        cards=cards,
        rationale=str(obj.get("rationale", "")),
        raw_text=raw,
        usage=resp.usage or {"elapsed_s": time.time() - started},
        assessment_updates=assessment_updates,
        state_label=assessment['state_label'] if assessment else None,
    )
