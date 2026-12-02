"""Shared evidence-reference citation aliases for Planner and Supervisor.

The LLM prompts expose both structured EvidenceSummary keys and compact TL;DR
header aliases. Validators in planner.py and supervisor.py must accept the same
namespace so a valid scientific citation cannot pass one stage and fail another.
"""

from __future__ import annotations
from .campaign_profiles import GOAL_PROFILES

import copy
import json
import re


def prompt_reference_roots(prompt: str) -> set[str]:
    """Data roots actually supplied to this role, including capability metadata."""
    try:
        payload = json.loads(prompt.splitlines()[-1])
    except (ValueError, IndexError):
        return set()
    return set(payload) - {"instructions"} if isinstance(payload, dict) else set()


def misrooted_input_path(ref: str, root: str, paths: set[str]) -> str | None:
    """The one path a mis-rooted absolute citation can resolve to, or ``None``.

    ``supply_signals`` is built into ``task_context`` while the model reads it as
    evidence, so a Planner may write
    ``evidence.supply_signals.near_miss.axes.iPAE.min_gap_to_boundary`` for a value the
    prompt really carries at
    ``task_context.supply_signals.near_miss.axes.iPAE.min_gap_to_boundary``. Rejecting
    it would discard the whole paid response over the root alone.

    The citation is recovered only when every one of these holds, so a citation can
    never be accepted by matching one familiar component of it:

    * the path as written does not resolve (checked by the caller);
    * ``root`` is a real top-level key of the payload that was sent;
    * ``root`` has **no** child by that name, so this is a mis-root rather than a
      fabricated sub-field of a block that does exist — ``evidence.axis_stats.invented``
      stays invalid, because ``evidence.axis_stats`` is real;
    * the **entire** remainder after the root resolves at exactly one path in the
      payload. Zero matches (a fabricated leaf) and two or more (an ambiguous
      abbreviation) both stay invalid.

    Resolution is against the literal payload that was transmitted, so this cannot
    drift from the prompt. A path whose value is JSON ``null`` counts as resolved:
    ``collect`` records a path for every node the payload contains, and the supply
    signals deliberately transmit ``{"status": "unknown", "value": null}`` because
    "unknown is never zero". Citing a field the prompt showed as unknown is a
    legitimate scientific citation. A path the payload never contained is not
    resolved and stays an ``unresolved_input_evidence_refs`` error.
    """
    rest = ref[len(root):]
    if not rest.startswith("."):
        return None  # an indexed root (root[0]...), not a mis-rooted field path
    remainder = rest[1:]
    first = re.split(r"[.\[]", remainder, maxsplit=1)[0]
    if not first or f"{root}.{first}" in paths:
        return None
    matches = sorted(path for path in paths
                     if path == remainder or path.endswith("." + remainder))
    return matches[0] if len(matches) == 1 else None


def lookup_sources(prompt: str, shared_context=None):
    """Controller-owned original lookup rows; never model-provided output."""
    try:
        body = json.loads(prompt.splitlines()[-1])
    except (ValueError, IndexError):
        body = {}
    initial = body.get("context_expansions") if isinstance(body, dict) else None
    facts = shared_context.get("facts") if isinstance(shared_context, dict) else None
    cached = facts.get("context_expansions") if isinstance(facts, dict) else None
    return [*(initial if isinstance(initial, list) else ()),
            *(cached if isinstance(cached, list) else ())]


def normalize_input_references(
    response: dict, prompt: str, allowed_refs: set[str], *, source_expansions=(),
) -> tuple[dict, list[dict[str, str]], list[str]]:
    """Resolve shortened field paths against this call's exact JSON input.

    Established EvidenceSummary-relative paths resolve under ``evidence``.
    Other abbreviations expand only to a unique existing suffix. Missing or ambiguous field paths
    remain errors even if the namespace validator accepts their prefix.
    Named evidence IDs and compact TLDR citations still use the schema validator.
    Raw model text is kept by the caller; this function returns a separate object.
    """
    try:
        payload = json.loads(prompt.splitlines()[-1])
    except (ValueError, IndexError):
        return response, [], []
    if not isinstance(payload, dict):
        return response, [], []
    # A typed citation is a lossless representation change, not a scientific
    # repair. Only refs actually shown in this goal-profile prompt may convert.
    # The row digest is checked before the string citation key drops that field;
    # raw response and conversion audit retain the original exact typed ref.
    from .identity import RecordRef, digest
    context = payload.get("task_context", {})
    context_profile = (context.get("profile")) if isinstance(context, dict) else None
    typed_refs = ({digest(ref): ref for ref in context.get("detail_refs", []) if isinstance(ref, dict)}
                  if isinstance(context, dict) and context_profile in GOAL_PROFILES else {})
    if (isinstance(context, dict) and context_profile in GOAL_PROFILES
            and "reference_transport" not in payload):
        # Packing may shorten the redundant catalog while preserving the row,
        # metric index or lookup result. Reuse the dependency reader's actual
        # transmitted record locations; do not fetch hidden archive contents.
        # The response still has to match the complete shown ref AND the
        # current snapshot's allowed key below. This adds no action authority.
        # Alias wire views have already been checked/restored by their codec;
        # canonical page verification must not run on their encoded ref strings.
        from .decision_dependencies import _visible_rows
        for ref, _ in _visible_rows(payload, source_expansions=source_expansions):
            try:
                supplied = RecordRef(**ref).to_dict()
            except (TypeError, ValueError, KeyError):
                continue
            typed_refs[digest(supplied)] = supplied
        # This tick's source cards: the Supervisor payload shows their exact refs
        # (hypotheses[].ref, candidates[].hypothesis_refs); detail_refs predate them.
        shown_cards = [h.get("ref") for h in payload.get("hypotheses") or [] if isinstance(h, dict)]
        shown_cards += [ref for c in payload.get("candidates") or [] if isinstance(c, dict)
                        for ref in c.get("hypothesis_refs") or []]
        for ref in shown_cards:
            try:
                supplied = RecordRef(**ref).to_dict()
            except (TypeError, ValueError, KeyError):
                continue
            if supplied["kind"] == "hypothesis":
                typed_refs[digest(supplied)] = supplied
    # CLI responses sometimes omit JSON string quotes in a three-part string
    # citation. Recover only an exact, unambiguous alias of a supplied reference;
    # never infer a namespace, row ID, or hash from a partial/foreign citation.
    unquoted_refs: dict[str, set[str]] = {}
    for supplied in typed_refs.values():
        parts = [supplied.get(k) for k in ("archive_id", "kind", "local_id")]
        if not all(isinstance(p, str) and not any(c in p for c in ',[]\"') for p in parts):
            continue
        alias = "[" + ",".join(parts) + "]"
        unquoted_refs.setdefault(alias, set()).add(RecordRef(**supplied).key)
    paths: set[str] = set()

    def collect(value, path=""):
        if path:
            paths.add(path)
        if isinstance(value, dict):
            for key, child in value.items():
                # JSON bracket notation can name a real dictionary key such as
                # routes["route::abc"]. Register actual keys, never infer a path.
                if path and isinstance(context, dict) and context_profile in GOAL_PROFILES:
                    paths.add(f"{path}[{json.dumps(str(key))}]")
                collect(child, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                collect(child, f"{path}[{index}]")

    collect(payload)
    shown_ref_keys = {RecordRef(**ref).key for ref in typed_refs.values()}
    # Goal tables are an exact representation of these same transmitted facts.
    # Accept both their visible coordinates and the original paths advertised
    # by the table legend. No archive/hidden row lookup or prefix-only acceptance.
    from .goal_presentation import expand
    expanded = copy.deepcopy(payload)
    expand(expanded)
    if expanded != payload:
        collect(expanded)
    fixed = copy.deepcopy(response)
    repairs: list[dict[str, str]] = []
    invalid: list[str] = []
    field_path = re.compile(r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*|\[\d+\])*")

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if (key == "evidence_refs" and isinstance(child, str)
                        and isinstance(context, dict) and context_profile in GOAL_PROFILES
                        and "reference_transport" not in payload
                        and ((child in shown_ref_keys and child in allowed_refs)
                             or (child in paths and evidence_ref_allowed(child, allowed_refs)))):
                    # One explicit, known citation has exactly one list meaning.
                    # Do not choose a reference, split prose, or fill an empty list.
                    value[key] = [child]
                    repairs.append({"from": child, "to": json.dumps([child]),
                                    "kind": "verified_singleton_citation_list"})
                    child = value[key]
                if key in {"evidence_refs", "baseline_refs"} and isinstance(child, list):
                    for index, ref in enumerate(child):
                        original_ref = ref
                        if key == "evidence_refs" and isinstance(ref, str) and ref.lstrip().startswith("{"):
                            try:
                                decoded = json.loads(ref)
                            except ValueError:
                                decoded = None
                            if isinstance(decoded, dict):
                                ref = decoded
                        if key == "evidence_refs" and isinstance(ref, dict):
                            try:
                                citation = RecordRef(**ref).key
                            except (TypeError, ValueError, KeyError):
                                invalid.append("malformed_typed_evidence_ref")
                                continue
                            if digest(ref) not in typed_refs or citation not in allowed_refs:
                                invalid.append("unresolved_typed_evidence_ref:" + citation)
                                continue
                            child[index] = citation
                            repairs.append({"from": original_ref if isinstance(original_ref, str) else json.dumps(ref, sort_keys=True), "to": citation,
                                            "kind": "verified_json_typed_citation" if isinstance(original_ref, str) else "verified_typed_citation"})
                            continue
                        if not isinstance(ref, str):
                            continue
                        if ref.startswith("input:"):
                            # Diagnostic/memory navigation emits this spelling.
                            # Apply the same existing, unique-block root repair
                            # as the unprefixed spelling. Missing/ambiguous data
                            # and invented children of real blocks stay invalid.
                            canonical = ref.removeprefix("input:")
                            if canonical not in paths:
                                root = canonical.split(".", 1)[0]
                                resolved = (misrooted_input_path(canonical, root, paths)
                                            if root in payload else None)
                                if resolved is not None:
                                    canonical = resolved
                            if canonical in paths and evidence_ref_allowed(canonical, allowed_refs):
                                child[index] = canonical
                                repairs.append({"from": ref, "to": canonical,
                                                "kind": "verified_input_navigation_path"})
                            else:
                                invalid.append(ref)
                            continue
                        aliases = unquoted_refs.get(ref, set())
                        if key == "evidence_refs" and len(aliases) == 1:
                            canonical = next(iter(aliases))
                            if canonical in allowed_refs:
                                child[index] = canonical
                                repairs.append({"from": ref, "to": canonical,
                                                "kind": "verified_unquoted_namespaced_citation"})
                                continue
                        if ref in paths:
                            continue
                        if ref.startswith("EvidenceSummary."):
                            # The prompt names this object EvidenceSummary; its
                            # JSON root is evidence. A misplaced top-level data
                            # citation can recover only to one existing path.
                            relative = ref.removeprefix("EvidenceSummary.")
                            canonical = "evidence." + relative
                            if canonical not in paths and relative in paths:
                                matches = [path for path in paths
                                           if path == relative or path.endswith("." + relative)]
                                if len(matches) == 1:
                                    canonical = relative
                            if canonical in paths and evidence_ref_allowed(canonical, allowed_refs):
                                child[index] = canonical
                                repairs.append({"from": ref, "to": canonical})
                            else:
                                invalid.append(ref)
                            continue
                        # Claude sometimes renders the candidate array as
                        # candidates.<candidate_id>.<field>. Resolve that form
                        # only when the ID occurs exactly once in this prompt and
                        # the requested field really exists on that entry.
                        if ref.startswith("candidates."):
                            remainder = ref.removeprefix("candidates.")
                            candidate_matches = [
                                (i, candidate["candidate_id"])
                                for i, candidate in enumerate(payload.get("candidates", []))
                                if isinstance(candidate, dict)
                                and isinstance(candidate.get("candidate_id"), str)
                                and remainder.startswith(candidate["candidate_id"] + ".")
                            ]
                            if candidate_matches:
                                if len(candidate_matches) == 1:
                                    i, candidate_id = candidate_matches[0]
                                    field = remainder[len(candidate_id) + 1:]
                                    canonical = f"candidates[{i}].{field}"
                                    if canonical in paths and evidence_ref_allowed(canonical, allowed_refs):
                                        child[index] = canonical
                                        repairs.append({"from": ref, "to": canonical})
                                        continue
                                invalid.append(ref)
                                continue
                        # A concrete candidate ID may name an array entry.
                        # Expand only that unique entry and an existing field;
                        # never reinterpret a nonexistent absolute input path.
                        candidate_matches = [
                            (i, candidate["candidate_id"])
                            for i, candidate in enumerate(payload.get("candidates", []))
                            if isinstance(candidate, dict)
                            and isinstance(candidate.get("candidate_id"), str)
                            and ref.startswith(candidate["candidate_id"] + ".")
                        ]
                        if candidate_matches:
                            if len(candidate_matches) == 1:
                                i, candidate_id = candidate_matches[0]
                                canonical = f"candidates[{i}]." + ref[len(candidate_id) + 1:]
                                if canonical in paths and evidence_ref_allowed(canonical, allowed_refs):
                                    child[index] = canonical
                                    repairs.append({"from": ref, "to": canonical})
                                    continue
                            invalid.append(ref)
                            continue
                        if (ref == "matched_exact_route_value" or ref.startswith("matched_exact_route_value.")) and "candidate_id" in value:
                            # A decision's relative route join belongs to that
                            # exact candidate, even when several candidates have
                            # the same field. Never borrow another candidate's join.
                            candidates = payload.get("candidates", [])
                            positions = [i for i, candidate in enumerate(candidates)
                                         if isinstance(candidate, dict)
                                         and candidate.get("candidate_id") == value["candidate_id"]]
                            candidate_path = f"candidates[{positions[0]}].{ref}" if len(positions) == 1 else ""
                            if candidate_path in paths and evidence_ref_allowed(candidate_path, allowed_refs):
                                child[index] = candidate_path
                                repairs.append({"from": ref, "to": candidate_path})
                            else:
                                invalid.append(ref)
                            continue
                        if ref.startswith("hypotheses."):
                            # The prompt lists hypotheses as objects, while model
                            # citations also use hypotheses.<exact hypothesis ID>.
                            # Resolve only an ID actually present in this call.
                            hypothesis_id = ref.removeprefix("hypotheses.")
                            hypotheses = payload.get("hypotheses", payload.get("active_hypotheses", []))
                            if (
                                isinstance(hypotheses, list)
                                and hypothesis_id in allowed_refs
                                and sum(isinstance(h, dict) and h.get("hypothesis_id") == hypothesis_id
                                        for h in hypotheses) == 1
                            ):
                                child[index] = hypothesis_id
                                repairs.append({"from": ref, "to": hypothesis_id})
                                continue
                        structured = "." in ref or "[" in ref
                        root = re.split(r"[.\[]", ref, maxsplit=1)[0]
                        if structured and (root in payload or root in {"EvidenceSummary", "hypotheses"}):
                            # An input root or object alias with a missing child is an
                            # invalid absolute path, never a suffix abbreviation, with
                            # exactly one exception: the root is a real
                            # top-level key but does not have this child at all, and the
                            # whole remainder resolves at exactly one path in the payload
                            # that was sent. That is a mis-rooted citation of a block the
                            # prompt really showed, not an abbreviation and not a
                            # fabricated sub-field of a real block.
                            canonical = (misrooted_input_path(ref, root, paths)
                                         if root in payload else None)
                            if canonical is not None and evidence_ref_allowed(canonical, allowed_refs):
                                child[index] = canonical
                                repairs.append({"from": ref, "to": canonical,
                                                "kind": "resolved_misrooted_input_path"})
                                continue
                            invalid.append(ref)
                            continue
                        # Compact TLDR/ID syntax is checked by the role validator;
                        # concrete roots and named-entry paths were checked above.
                        if not field_path.fullmatch(ref):
                            continue
                        # Existing citations use EvidenceSummary-relative paths.
                        # Supervisor also repeats some evidence in selector_context;
                        # that copy must not make the established namespace ambiguous.
                        evidence_path = "evidence." + ref
                        if (
                            structured
                            and evidence_path in paths
                            and evidence_ref_allowed(ref, allowed_refs)
                            and evidence_ref_allowed(evidence_path, allowed_refs)
                        ):
                            child[index] = evidence_path
                            repairs.append({"from": ref, "to": evidence_path})
                            continue
                        if not structured and evidence_ref_allowed(ref, allowed_refs):
                            continue
                        matches = sorted(path for path in paths if path.endswith("." + ref)
                                         and evidence_ref_allowed(path, allowed_refs))
                        if len(matches) == 1:
                            child[index] = matches[0]
                            repairs.append({"from": ref, "to": matches[0]})
                        else:
                            invalid.append(ref)
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(fixed)
    return fixed, repairs, list(dict.fromkeys(invalid))


_UNQUOTED_KEY = re.compile(r"\[(?!\d+\])(?!\")[^\]]*\]")
_ANNOTATION = re.compile(r"^\S+?(?:\s*\(.*\)|\s*[=:]\s+\S.*|\s+\S.*|=\S.*)$", re.DOTALL)


def invalid_citation_code(ref) -> str:
    """A diagnostic code for a citation string that did not resolve (never a repair).

    ``unquoted_dict_key``: a bracket key that is neither a list index nor a quoted key,
    e.g. ``routes[route::abc]`` (written ``routes.route::abc`` or ``routes["route::abc"]``).
    ``annotated_citation``: a path followed by prose or a value, e.g. ``path (note)``,
    ``path=value`` or ``path: value``; a citation is the bare path. Anything else that is
    absent or ambiguous in the exact input is ``unresolved_input_path``.
    """
    if not isinstance(ref, str) or not ref.strip():
        return "empty_or_non_string_citation"
    text = ref.strip()
    if text.startswith("{"):
        return "unresolved_typed_evidence_ref"
    if _UNQUOTED_KEY.search(text.split(" ", 1)[0]):
        return "unquoted_dict_key"
    if _ANNOTATION.match(text):
        return "annotated_citation"
    return "unresolved_input_path"


EVIDENCE_REF_PREFIXES = {
    "axis_stats",
    "strict_qualification_contract",
    "independent_evaluations",
    "diagnostic_metric_stats",
    "refilter_role_health",
    "design_examples",
    "execution_realization",
    "joint_patterns",
    "family_route_accounting",
    "family_comparison",
    "recent_ticks_history",
    "refold_probe_outcomes",
    "remediation_outcomes",
    "diagnosis_outcomes",
    "state_label",
    "route_values",
    "route_replay",
    "route_value_replay",
    "objective_summary",
    "diversity_summary",
    "selector_context",
    "mode_mixture_ranges",
    # Evidence TL;DR aliases used in model citations. These are header-only
    # summaries from planner.evidence_tldr(), so they may not appear as
    # top-level keys in build_evidence_for_prompt() but must still be valid
    # citations.
    "run_SU",
    "raw_strict",
    "recorded_gpu_h_total",
    "SU_per_worker_gpu_h",
    "SU/GPUh_recent",
    "SU/recorded-GPUh_total",
    "SU/allocated-worker-GPUh_total",
    "SU_HWM/allocated-worker-GPUh_total",
    "route_feedback_SU/recorded-GPUh_recent",
    "route_feedback_SU/recorded-GPUh_total",
    "strict_per_SU_total",
    "top_bin_share",
    "top_bin_share(live,all)",
    "strict_su_top_bin_share",
    "strict_su_top_bin_share(live,winners)",
    "strict_su_top_bin_share(live,strict_records)",
    "strict_record_bin_share(live)",
    "duplicate_fraction",
    "basin",
    "dry_since_last_SU",
    "untried_cross_family_candidates",
    "execution_gap_under-tested",
    "top_diagnostic_blocker",
    "diagnostic_summary",
    "diagnostic_improvement_score",
    "diagnostic_improvement_axes",
    "negative_evidence",
    "hard_target_signal",
    "best_design",
    "nearest_miss",
    "remaining_wall_h",
    # Natural aliases produced by LLM citations during cold start / active-card
    # reasoning. These are not always literal EvidenceSummary keys, but rejecting
    # them causes harmless scientific citations to trigger schema fallback. Do
    # not include broad ID prefixes such as "result"/"result_id" here; concrete
    # result citations must resolve against allowed_refs.
    "EvidenceSummary",
    "cross_family_escape",
    "hyp_cross_family_escape",
    "diagnostic_i4_mcts",
    "warmstart",
    "hypotheses",
    "hypothesis_refs",
    "hypothesis_ids",
}


# Compact namespace citations are summary references, not concrete result IDs.
# Keep this set explicit so tightening concrete route/result validation does not
# accidentally reject valid high-level citations such as route_values::complexa_beam.

# Source-scoped diagnostic-axis citations are produced by format_diagnostic_summary,
# e.g. min_ipae[src=complexa_beam:32]. They are summary citations, not
# concrete result IDs. Keep the set explicit so arbitrary bracketed strings do
# not bypass evidence validation.
SOURCE_SCOPED_DIAGNOSTIC_AXIS_REFS = {
    "avg_ipsae",
    "binder_pLDDT_avg",
    "binder_pTM_avg",
    "buried_sasa",
    "hotspot_rmsd",
    "interface_dG",
    "interface_hbonds",
    "interface_unsat_hbonds",
    "ipTM",
    "max_ipsae",
    "min_ipae",
    "shape_complementarity",
}

COMPACT_NAMESPACE_PREFIXES = {
    "axis_stats",
    "strict_qualification_contract",
    "independent_evaluations",
    "diagnostic_metric_stats",
    "diversity_summary",
    "execution_realization",
    "hypotheses",
    "hypothesis_refs",
    "hypothesis_ids",
    "joint_patterns",
    "family_route_accounting",
    "family_comparison",
    "objective_summary",
    "recent_ticks_history",
    "refilter_role_health",
    "refold_probe_outcomes",
    "remediation_outcomes",
    "diagnosis_outcomes",
    "route_value_replay",
    "route_values",
    "selector_context",
    "mode_mixture_ranges",
}

COMPACT_UNDERSCORE_PREFIXES = {
    "route_replay",
    "route_value_replay",
}


def canonical_typed_ref_key(ref: object) -> str | None:
    """``RecordRef.key`` spelling of a serialized ``[archive_id, kind, local_id]`` citation.

    The campaign prompt tells both roles that a serialized typed citation is a JSON
    ARRAY string with three entries. ``RecordRef.key`` writes that array with compact
    separators, so a model that spells the same array with spaces (or as a real JSON
    list) produces a different string for the same record. This returns the canonical
    spelling so the caller can run the ordinary membership test on it, and ``None`` for
    anything that is not a three-string typed citation. It never raises: a decode failure
    is a silent non-match, because ``_validate_schema`` turns exceptions into
    ``malformed_schema`` and would hide the real reason.
    """
    parts = ref
    if isinstance(parts, str):
        text = parts.strip()
        if not text.startswith("["):
            return None
        try:
            parts = json.loads(text)
        except (ValueError, TypeError, RecursionError):
            return None
    if not isinstance(parts, (list, tuple)) or len(parts) != 3:
        return None
    if not all(isinstance(part, str) and part for part in parts):
        return None
    return json.dumps(list(parts), separators=(",", ":"))


def evidence_ref_allowed(ref: object, allowed_refs: set[str]) -> bool:
    """Shared citation validator for Planner and Supervisor.

    Broad namespace aliases are allowed only as literal field names or structured
    field citations. Concrete result/route IDs must either be exact allowed refs
    or use a suffix that is already present in allowed_refs. This prevents
    hallucinated IDs such as ``result_fake`` or ``route::fake`` from passing just
    because their prefix is familiar.

    A serialized typed citation is additionally accepted when its canonical
    ``RecordRef.key`` spelling is itself an allowed ref. That is a representation
    change, never a repair: the canonical key still has to be in ``allowed_refs``,
    so a typed citation naming a foreign archive, an unknown kind or an unsupplied
    row is still rejected. The decoded parts are never matched individually, so a
    hallucinated ref cannot be laundered by one familiar component.
    """
    return accepting_form(ref, allowed_refs) is not None


def accepting_form(ref: object, allowed_refs: set[str]) -> str | None:
    """The form under which ``evidence_ref_allowed`` accepts ``ref`` (None: rejected).

    The form does not change acceptance; it only says which rule accepted the citation,
    so the lenient forms (``LENIENT_FORMS``) can be audited.
    """
    if not isinstance(ref, str) or not ref.strip():
        return None
    ref = ref.strip()
    if ref in allowed_refs or ref in EVIDENCE_REF_PREFIXES:
        return "exact"
    canonical = canonical_typed_ref_key(ref)
    if canonical is not None:
        return "typed" if canonical in allowed_refs else None
    if ref.startswith("state="):
        return "state"
    if "[src=" in ref:
        axis = ref.split("[src=", 1)[0].strip()
        if axis in SOURCE_SCOPED_DIAGNOSTIC_AXIS_REFS:
            return "source_scoped"
    if "=" in ref:
        key = ref.split("=", 1)[0].strip()
        if key in allowed_refs or key in EVIDENCE_REF_PREFIXES:
            return "key_value"

    for prefix in ("result_id", "result"):
        for sep in ("::", ":"):
            marker = prefix + sep
            if ref.startswith(marker):
                return "result_id" if ref[len(marker):] in allowed_refs else None

    if ref.startswith("route::"):
        return "exact" if ref in allowed_refs else None

    for prefix in ("design_examples", "recipe"):
        if ref.startswith(prefix + "::") or ref.startswith(prefix + ":"):
            return "exemplar"

    namespace_prefixes = COMPACT_NAMESPACE_PREFIXES & (set(EVIDENCE_REF_PREFIXES) | set(allowed_refs))
    if any(ref.startswith(prefix + "::") or ref.startswith(prefix + ":") for prefix in namespace_prefixes):
        return "compact_namespace"

    underscore_prefixes = COMPACT_UNDERSCORE_PREFIXES & (set(EVIDENCE_REF_PREFIXES) | set(allowed_refs))
    if any(ref.startswith(prefix + "_") for prefix in underscore_prefixes):
        return "compact_namespace"

    prefixes = set(EVIDENCE_REF_PREFIXES) | set(allowed_refs)
    return "path" if any(
        ref.startswith(prefix + ".")
        or ref.startswith(prefix + "[")
        for prefix in prefixes
    ) else None


#: Forms the validator accepts by their form alone. The call record lists each such
#: citation that does not verify against the input as ``unverified``.
LENIENT_FORMS = frozenset({"state", "key_value", "exemplar", "compact_namespace"})


def cited_strings(obj) -> list[str]:
    """Every string citation of a role output (``evidence_refs`` and ``baseline_refs`` lists)."""
    out = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("evidence_refs", "baseline_refs") and isinstance(value, list):
                out.extend(ref for ref in value if isinstance(ref, str))
            else:
                out.extend(cited_strings(value))
    elif isinstance(obj, list):
        for value in obj:
            out.extend(cited_strings(value))
    return out


def _input_value(payload: dict, key: str):
    """``(found, value)`` of ``key`` in the input: a top-level, evidence or task_context member."""
    for root in (payload, payload.get("evidence"), payload.get("task_context")):
        node, found = root, isinstance(root, dict)
        for part in key.split("."):
            if not (isinstance(node, dict) and part in node):
                found = False
                break
            node = node[part]
        if found:
            return True, node
    return False, None


def _same_value(text: str, actual) -> bool:
    """The cited value is the input's: the same string or JSON scalar, a member of a collection, or a
    number equal to the input's at the decimals the citation wrote."""
    text = text.strip().strip("'\"")
    if isinstance(actual, dict):
        return text in actual
    if isinstance(actual, list):
        return any(_same_value(text, item) for item in actual)
    if isinstance(actual, bool) or actual is None:
        return text.lower() == json.dumps(actual)
    if isinstance(actual, (int, float)):
        try:
            number = float(text)
        except ValueError:
            return False
        decimals = len(text.split(".", 1)[1]) if "." in text and "e" not in text.lower() else None
        return number == actual or (decimals is not None and round(actual, decimals) == number)
    return text == str(actual)


def _input_names(value, names=None) -> set:
    """Every dictionary key and string value of the input."""
    names = set() if names is None else names
    if isinstance(value, dict):
        for key, child in value.items():
            names.add(str(key))
            _input_names(child, names)
    elif isinstance(value, list):
        for child in value:
            _input_names(child, names)
    elif isinstance(value, str):
        names.add(value)
    return names


def unverified_citations(refs, prompt: str, allowed_refs: set[str]) -> list[dict]:
    """Accepted lenient-form citations that do not verify against this call's input.

    Acceptance is unchanged (``evidence_ref_allowed``); this only labels. ``state=X`` is compared
    with the input's state label and ``key=value`` with the input's value at ``key``
    (``value_mismatch``, or ``no_target`` when the input has no such value); ``design_examples::``,
    ``example*::``, ``recipe::`` and compact-namespace citations must name an id, key or value the
    input holds (``no_target``). Grounding statistics count these apart from verified citations.
    """
    try:
        payload = json.loads(prompt.splitlines()[-1])
    except (ValueError, IndexError, AttributeError):
        payload = {}
    payload = payload if isinstance(payload, dict) else {}
    names, out = None, []
    for ref in refs:
        form = accepting_form(ref, allowed_refs)
        if form not in LENIENT_FORMS:
            continue
        text = ref.strip()
        if form in ("state", "key_value"):
            key, _, value = text.partition("=")
            found, actual = _input_value(payload, "state_label" if form == "state" else key.strip())
            reason = ("no_target" if not found else None if _same_value(value, actual) else "value_mismatch")
        else:
            if "::" in text or ":" in text:
                target = text.split("::" if "::" in text else ":", 1)[1].strip()
            else:  # compact underscore prefix (route_replay_<id>, route_value_replay_<id>)
                prefix = max((p for p in COMPACT_UNDERSCORE_PREFIXES if text.startswith(p + "_")), key=len)
                target = text[len(prefix) + 1:].strip()
            names = _input_names(payload) if names is None else names
            reason = None if target in allowed_refs or target in names else "no_target"
        if reason:
            out.append({"ref": text[:200], "form": form, "status": "unverified", "reason": reason})
    return out


# These roots refer literally to the role input. Other citation forms have their
# own interpretation (e.g. a result ID or an EvidenceSummary-relative alias).
_WIRE_PATH = re.compile(r'(?:task_context|evidence|context_pages|context_expansions|context_scope_results|context_structure_summaries|context_dependency_evidence)(?=[.\[])')
_PATH_PART = re.compile(r'\.([^.[\]\s]+)|\[(\d+)\]|\[("(?:[^"\\]|\\.)*")\]')


def wire_path_citations(refs, *, rounds=None, usage=None):
    """Locate literal paths in verified role inputs, including their static context. Round numbers are one-based."""
    paths = {}
    for ref in refs:
        root = _WIRE_PATH.match(ref)
        if not root or ref in paths:
            continue
        parts = [root.group()]
        pos = root.end()
        while part := _PATH_PART.match(ref, pos):
            key, index, quoted = part.groups()
            try:
                parts.append(key if key is not None else int(index) if index is not None else json.loads(quoted))
            except ValueError:
                break
            pos = part.end()
        if pos == len(ref):
            paths[ref] = parts
    if not paths:
        return []
    if rounds is None:
        from .llm.input_audit import read_call_inputs
        _, rounds = read_call_inputs(usage)

    def present(body, parts):
        for part in parts:
            if isinstance(part, int) and isinstance(body, list) and part < len(body):
                body = body[part]
            elif isinstance(part, str) and isinstance(body, dict) and part in body:
                body = body[part]
            else:
                return False
        return True

    rows = []
    for ref, parts in paths.items():
        matched = [i for i, bodies in enumerate(rounds, 1) if any(present(body, parts) for body in bodies)]
        reason = "no_target" if rounds and all(rounds) else "input_unavailable"
        rows.append({"ref": ref, "form": "path", "status": "verified", "input_rounds": matched}
                    if matched else {"ref": ref, "form": "path", "status": "unverified", "reason": reason})
    return rows
