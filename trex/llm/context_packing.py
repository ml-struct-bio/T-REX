"""Deterministic presentation packing; never edit identities or numeric values.

Packing contract:

* The whole request (system + messages, JSON-escaped) never exceeds
  ``MAX_REQUEST_BYTES``. Lookup results (``context_expansions``/``context_pages``)
  are never altered; the rest of the body is packed into the remaining room.
* A bounded lookup always fits, and so does a refusal after it. The ceiling is
  split once, additively, so the guarantee is arithmetic rather than
  empirical::

      MAX_REQUEST_BYTES = CORE_REQUEST_BYTES + LOOKUP_RESERVE_BYTES + REFUSAL_RESERVE_BYTES
            200,000     =      97,600        +       98,304         +       4,096

  ``lookup_dialogue`` admits at most ``LOOKUP_RESERVE_BYTES`` of transmitted
  lookup bytes (``REFUSAL_KEY`` entries already in the body count against the same
  reserve); at most ``LIMITS["max_lookup_rounds"]`` refusal entries of
  ``REFUSAL_MAX_BYTES`` each can still be appended afterwards; and the fully packed
  presentation core is kept within ``CORE_REQUEST_BYTES`` by the declared caps.
  The three terms are disjoint, so their sum is the ceiling by construction.
  ``LOOKUP_RESERVE_BYTES`` is 1.5x ``LIMITS["max_expanded_bytes"]`` (65,536 raw):
  the reserve is counted in transmitted bytes, and real campaign result rows inflate by
  about 5% under JSON escaping, so four of them (68,887 B transmitted) fit inside
  the advertised four-ref lookup.
* ``MAX_REQUEST_BYTES`` counts transmitted (JSON-escaped, ``ensure_ascii``) bytes,
  which is strictly more than the ``system + "\\n" + prompt`` raw bytes that
  ``ProviderBudget.reserve`` charges against the frozen
  ``provider_limits.max_prompt_bytes``. The packer is therefore always the stricter
  of the two gates. Measured on the live campaign transport (claude-opus-5 through
  the CLI, prompt written to stdin): 108,282 transmitted bytes = 45,655 input tokens
  (2.37 B/token) against a reported 1,000,000-token context window, so 200,000 bytes
  is about 84k input tokens -- far inside both the window and the CLI's stdin path.
* Which key is kept, compacted or dropped -- and in which order -- is declared in
  ``trex.llm.retention_policy``; ``STEPS`` is derived from that table. A key the
  table does not classify is reported in ``context_packing.unclassified_paths``
  and fails the retention-policy test, instead of being silently stubbed.
* Nothing protected is silently forgotten: a reduced item keeps its exact typed
  detail_ref (or the collection's index_ref) and every reduction is listed with
  before/after counts in ``context_packing.omissions``. Numbers are never rounded
  or truncated; narrative text is bounded only with an explicit marker.

``tiered_lookup_packing`` under the structural profile (under
``target_frame_campaign`` these steps are no-ops):

* **System/body split.** Members that are static by construction -- the reviewed
  priors, the packaged method descriptions, the capability runtime notes (``capability_notes``
  keys), the constant ``ACTION_SCHEMA`` entries and the constant row/index legends --
  travel in a ``STATIC CONTEXT`` block appended to the role's system prompt, byte-identical
  across the run's calls of that role so the provider can cache it. The body keeps
  ``task_context.static_context`` (members, form, sha256) and per-member stubs. The
  ceiling still counts the whole request (``request_bytes(system, body)``), so moving
  text into the system prompt never enlarges the effective budget.
* **Static before evidence.** ``static_compact`` (FULL -> COMPACT static block) is a
  declared tier that runs before any per-design row is reduced; the COMPACT block is
  also byte-identical per run and role (two cacheable variants).
* **Evidence-first rows.** Rows arrive in ``trex.llm.row_priority`` order; a row the
  ladder demotes becomes an exact ``input_row_index`` entry before anything is dropped.
* ``pack_request`` returns the assembled system prompt and, for validation, the
  *effective* payload: the body with every static member put back at its own path, so a
  citation of a member the model read in the system prompt resolves at the member's own path.
"""
from __future__ import annotations
from copy import deepcopy
from ..campaign_profiles import modern_reasoning

import copy
import json
import time

from ..identity import digest
from ..context_profiles import efficient, retain_memory
from . import retention_policy
from .context_limits import context_limits, profile_of

# Operational byte ceiling, not a claim about any provider's token window. These module
# constants are the DEFAULT (target-frame) profile; the structural profile's ceiling is in
# ``trex.llm.context_limits`` and ``pack`` resolves it from the body.
MAX_REQUEST_BYTES = context_limits()["max_request_bytes"]
# Transmitted twin of LIMITS["max_expanded_bytes"] (65,536 raw), with 50% headroom
# for JSON escaping so the advertised four-ref lookup is actually servable.
LOOKUP_RESERVE_BYTES = context_limits()["lookup_reserve_bytes"]
# Structural: typed refusals of unserved lookups travel with the lookup results and are
# counted in the same transmitted lookup bytes; one entry is at most REFUSAL_MAX_BYTES.
REFUSAL_KEY = "context_lookup_refused"
REFUSAL_MAX_BYTES = 2048
# A refusal appended after a maximal granted lookup is not re-checked against the
# reserve, so the ceiling reserves LIMITS["max_lookup_rounds"] entries for it.
REFUSAL_RESERVE_BYTES = 2 * REFUSAL_MAX_BYTES
assert REFUSAL_RESERVE_BYTES == context_limits()["refusal_reserve_bytes"]
CORE_REQUEST_BYTES = MAX_REQUEST_BYTES - LOOKUP_RESERVE_BYTES - REFUSAL_RESERVE_BYTES
LOOKUP_KEYS = ("context_expansions", "context_pages", "context_scope_results", "context_dependency_evidence",
               "context_structure_summaries", "context_lookup_rounds_remaining", REFUSAL_KEY)
PROFILE = "tiered_lookup_packing"
RETENTION_PROFILE = retention_policy.PROFILE
STATIC_PROFILE = "system_static_context"
STATIC_KEY = "static_context"
#: The receipt-note keys of a capability: exactly ``campaign_runtime.capability_notes_row``,
#: whose snapshot row (``static_context_refs.capability_notes``) holds them as well.
STATIC_CAPABILITY_NOTES = ("omitted_parameter_defaults", "runtime_evidence", "limitations", "refinement_cost_model")
#: The capability specification members that are static per run (resolved method spec)
#: and are not the action contract also travel in the STATIC CONTEXT block. native_parameters (the
#: action contract, kept whole and factored by the packed core) stay in the body; the Proton
#: capability stays whole in the body.
STATIC_CAPABILITY_SPEC = ("output_bound_semantics", "control_support", "scope", "solver_profile_id",
                          "desired_direction")
STATIC_SPEC_EXCLUDED_FAMILIES = frozenset({"proton_pottsmpnn_redesign"})
#: Supervisor action-schema prose the system rules restate (``decision_context.core_view``).
ACTION_SCHEMA_PROSE = frozenset({"initial_canonical_evaluation_reservation", "rejections", "budget", "request_id",
                                 "reason_ref_source"})
#: ACTION_SCHEMA entries the projection may override (``campaign_runtime.project``: a control
#: review replaces action_enum/scope, a planning review replaces evaluate_more and adds
#: observation_request_item when an observation protocol is executable). They always stay in the
#: body, so the STATIC CONTEXT block is the same for every review scope of a run.
ACTION_SCHEMA_SCOPED = frozenset({"action_enum", "scope", "evaluate_more", "observation_request_item"})
OPTIONAL_SUMMARY_COLLECTIONS = (
    "recent_ticks_history", "design_examples",
    "independent_evaluations", "diagnostic_metric_stats",
    "route_values", "advisory_prediction_designs", "advisory_mouse_designs", "novelty_designs",
)


def request_bytes(system_prompt, payload) -> int:
    """Transmitted bytes of one role request (the same measure the ceiling uses)."""
    return len(json.dumps({"system": system_prompt, "messages": [
        {"role": "user", "content": payload}]}, ensure_ascii=True).encode())


def encode(body) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def lookup_cost(body, system_prompt) -> int:
    """Transmitted bytes the lookup keys add to ``body`` (independent of packing)."""
    base = {k: v for k, v in body.items() if k not in LOOKUP_KEYS}
    return request_bytes(system_prompt, encode(body)) - request_bytes(system_prompt, encode(base))


# ---------------------------------------------------------------------------
# System/body split (structural): the static block travels with the body being packed.
# ---------------------------------------------------------------------------

class _Request(dict):
    """The body under packing plus the system-prompt static block that travels with it.

    ``static`` is rooted like the body (``{"task_context": {...}}``) or ``None`` (target-frame /
    no split); ``static_form`` is ``"full"`` or ``"compact"``.
    """

    def __init__(self, body, base_system):
        super().__init__(body)
        self.base_system = base_system
        self.static = None
        self.static_form = None


def _static_header(form, sha256):
    return f"\n\nSTATIC CONTEXT ({form}; sha256 {sha256}); same task_context paths:\n"


def system_prompt_of(out) -> str:
    """The system prompt actually transmitted with ``out``."""
    static = getattr(out, "static", None)
    if not static:
        return getattr(out, "base_system", "")
    return out.base_system + _static_header(out.static_form, digest(json.loads(encode(static)))) + encode(static)


def _request_size(out) -> int:
    return request_bytes(system_prompt_of(out), encode(out))


def _static_members(static) -> list:
    """The member paths the STATIC CONTEXT block holds (``<family>`` = every family listed there)."""
    context = (static or {}).get("task_context") or {}
    members = []
    for key, value in sorted(context.items()):
        if key == "methods":
            keys = sorted({k for method in value.values() for k in method})
            members.append("task_context.methods.<family>.{" + ",".join(keys) + "}")
        elif key == "reviewed_priors":
            members.append(f"task_context.{key}")
        else:
            members.append(f"task_context.{key}.{{" + ",".join(sorted(value)) + "}")
    return members


def _mark_static(out):
    """(Re)state ``task_context.static_context`` for the static block now attached to ``out``."""
    context = _context(out)
    if not out.static:
        context.pop(STATIC_KEY, None)
        return
    context[STATIC_KEY] = {
        "profile": STATIC_PROFILE, "form": out.static_form, "sha256": digest(json.loads(encode(out.static))),
        "where": "system", "members": _static_members(json.loads(encode(out.static))),
        "full_rows": "presentation.static_context_refs"}


def _split_static(out):
    """Structural: move the members that are static by construction into ``out.static`` (FULL form)."""
    if not _modern(out):
        return
    from ..execution.control_actions import ACTION_SCHEMA
    context = _context(out)
    moved = {}
    priors = context.get("reviewed_priors")
    if isinstance(priors, dict) and not priors.get("in_system_prompt"):
        moved["reviewed_priors"] = priors
        context["reviewed_priors"] = {"in_system_prompt": STATIC_KEY, "sha256": priors.get("sha256")}
    from ..method_view import METHOD_DESCRIPTION_KEYS
    methods = {}
    for family, method in sorted((context.get("methods") or {}).items()):
        if isinstance(method, dict):
            keys = (*METHOD_DESCRIPTION_KEYS, *STATIC_CAPABILITY_NOTES,
                    *(() if family in STATIC_SPEC_EXCLUDED_FAMILIES else STATIC_CAPABILITY_SPEC))
            kept = {k: method.pop(k) for k in keys if k in method}
            parameters = method.get("native_parameters")
            descriptions = {}
            for name, rule in (parameters.items() if isinstance(parameters, dict) else ()):
                if isinstance(rule, dict) and "description" in rule:
                    descriptions[name] = {"description": rule.pop("description")}
            if descriptions:
                kept["native_parameters"] = descriptions
            if kept:
                methods[family] = kept
    if methods:
        moved["methods"] = methods
    schema = context.get("action_schema")
    if isinstance(schema, dict):
        constant = {k: schema.pop(k) for k in sorted(schema)
                    if k in ACTION_SCHEMA and k not in ACTION_SCHEMA_SCOPED and schema[k] == ACTION_SCHEMA[k]}
        if constant:
            moved["action_schema"] = constant
    for key, inner in (("input_row_coverage", "row_legend"), ("input_row_index", "legend")):
        container = context.get(key)
        if isinstance(container, dict) and inner in container:
            moved[key] = {inner: container.pop(inner)}
    if moved:
        out.static, out.static_form = {"task_context": moved}, "full"
        _mark_static(out)


def _compact_static(static, *, supervisor):
    """The COMPACT static block: the declared core form of each static member (role-specific)."""
    from ..decision_context import core_receipt_notes, compact_parameter_defaults
    context = static.get("task_context") or {}
    out = {}
    priors = context.get("reviewed_priors")
    if isinstance(priors, dict):
        from ..target_context import direct_prior_view
        out["reviewed_priors"] = direct_prior_view(priors)
    # A method's description and live execution contract use the same family path.
    # Retain input/output meanings together with the mechanism; source records stay
    # available through the static receipts.
    methods = {}
    for family, method in (context.get("methods") or {}).items():
        compact = {k: method[k] for k in ("role", "inputs", "outputs", "mechanism",
                                          "output_bound_semantics")
                   if k in method}
        descriptions = {
            name: {"description": rule["description"]}
            for name, rule in (method.get("native_parameters") or {}).items()
            if isinstance(rule, dict) and "description" in rule
        }
        if descriptions:
            compact["native_parameters"] = descriptions
        receipt = core_receipt_notes(method, limitations=not supervisor)
        if receipt:
            compact["receipt_notes"] = receipt
        defaults = method.get("omitted_parameter_defaults")
        if isinstance(defaults, dict):
            values = compact_parameter_defaults(defaults, meanings_only=supervisor)
            if values:
                compact["omitted_parameter_defaults"] = values
        if isinstance(method.get("refinement_cost_model"), dict):
            compact["refinement_cost_model"] = method["refinement_cost_model"]
        if compact:
            methods[family] = compact
    if methods:
        out["methods"] = methods
    schema = context.get("action_schema")
    if isinstance(schema, dict):  # the Planner keeps only the entries its own prompt cites
        kept = {k: v for k, v in schema.items()
                if (k not in ACTION_SCHEMA_PROSE if supervisor else k in PLANNER_ACTION_SCHEMA)}
        if kept:
            out["action_schema"] = kept
    # The row legend restates code constants (strict axes, PH tiers, geometry bins), so it is
    # omitted, as in the packed core; the index legend says how to read and request the index
    # entries, so it stays.
    if "input_row_index" in context:
        out["input_row_index"] = context["input_row_index"]
    return {"task_context": out}


def _static_compact(out):
    static = getattr(out, "static", None)
    if not static or out.static_form != "full":
        return None
    before = len(encode(static))
    out.static, out.static_form = _compact_static(static, supervisor="candidates" in out), "compact"
    _mark_static(out)
    return {"path": "system.static_context", "form": "compact", "previous_bytes": before,
            "bytes": len(encode(out.static)),
            "note": "priors -> selected claims/conditions/sources retained, methods -> mechanism/input/output meanings and fixed-size "
                    "receipt_notes (+ Planner: parameter -> initial value), Planner action schema -> omitted "
                    "(cards, not actions), Supervisor action schema prose -> omitted, row legend -> omitted; "
                    "full members via static_context_refs"}


def effective_payload(out, *, expand_goal_tables=True, expand_decision_values=True) -> str:
    """The transmitted body with every static member back at its own path (validation view).

    Nothing is added that was not transmitted: it is the user message plus the system
    prompt's STATIC CONTEXT block, merged, so citation paths resolve as one input.
    """
    merged = copy.deepcopy(dict(out))
    if expand_decision_values and "decision_shared" in merged:
        from .decision_sharing import expand as expand_values
        merged = expand_values(merged)
    from ..goal_presentation import expand
    if expand_goal_tables:
        expand(merged)
    static = (getattr(out, "static", None) or {}).get("task_context") or {}
    context = merged.get("task_context")
    if not static or not isinstance(context, dict):
        return encode(merged)
    context.pop(STATIC_KEY, None)
    _merge_static(context, static)
    return encode(merged)


def _merge_method_fields(target, source):
    """Rejoin disjoint static/live method leaves, including parameter descriptions."""
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_method_fields(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _merge_static(context, static):
    """Put each static member back at its own path in ``context`` (in place)."""
    for key, value in static.items():
        if key == "reviewed_priors":
            context[key] = copy.deepcopy(value)
        elif key == "methods":
            methods = context.setdefault("methods", {})
            for family, description in value.items():
                _merge_method_fields(methods.setdefault(family, {}), description)
        else:
            target = context.get(key)
            if isinstance(target, dict):
                target.update(copy.deepcopy(value))


# ---------------------------------------------------------------------------
# Reduction steps. Each mutates ``out`` and returns an omission record or None.
# ---------------------------------------------------------------------------

def _context(out):
    value = out.get("task_context")
    return value if isinstance(value, dict) else {}


def _trim_collection(collection, keep, path, *, removable=lambda item: True, note=None):
    """Keep the newest ``keep`` removable items (dict or list ``items``); protected items stay."""
    if not isinstance(collection, dict) or not isinstance(collection.get("items"), (dict, list)):
        return None
    items = collection["items"]
    pairs = list(items.items()) if isinstance(items, dict) else list(enumerate(items))
    candidates = [k for k, v in pairs if removable(v)]
    drop = set(candidates[:-keep] if keep else candidates)
    if not drop:
        return None
    before = len(pairs)
    kept = [(k, v) for k, v in pairs if k not in drop]
    new_items = dict(kept) if isinstance(items, dict) else [v for _, v in kept]
    collection["items"] = new_items
    collection["shown"] = len(new_items)
    if "total" in collection and "omitted" in collection:
        collection["omitted"] = collection["total"] - len(new_items)
    record = {"path": path, "previously_shown": before, "shown": len(new_items), "total": collection.get("total")}
    if note:
        record["note"] = note
    return record


def _evidence_summaries(keep):
    def step(out):
        records = []
        for key in OPTIONAL_SUMMARY_COLLECTIONS:
            collection = (out.get("evidence") or {}).get(key)
            if (key == "design_examples" and isinstance(collection, dict)
                    and isinstance(collection.get("items"), (dict, list))):
                from ..design_examples import RECENT_PATTERN, selected_designs, lifetime_designs
                items = collection.get("items", [])
                rows = list(items.values()) if isinstance(items, dict) else items
                recent = selected_designs(rows, RECENT_PATTERN)
                lifetime = lifetime_designs(rows)
                retained = {digest(row) for row in (recent[-keep:] + lifetime[-keep:])} if keep else set()
                record = _trim_collection(collection, 0, "evidence." + key,
                    removable=lambda row: digest(row) not in retained,
                    note="Original recent-pattern and lifetime view limits applied separately; shared rows kept once.")
            elif (key == "route_values" and isinstance(collection, dict)
                    and isinstance(collection.get("items"), list)):
                from ..route_feedback import bounded_routes
                before = collection["items"]
                retained = bounded_routes(before, keep)
                record = None
                if retained["items"] != before:
                    collection.update({k: v for k, v in retained.items() if k not in ("total", "feedback_total")})
                    if "omitted" in collection:
                        collection["omitted"] = collection["total"] - collection["shown"]
                    record = {"path": "evidence.route_values", "previously_shown": len(before),
                              "shown": collection["shown"], "total": collection.get("total"),
                              "note": "Original value and feedback limits applied independently; shared identity once."}
            else:
                record = _trim_collection(collection, keep, "evidence." + key)
            if record:
                records.append(record)
        return records
    return step


def _memory_part(part):
    def step(out):
        memory = out.get("cross_campaign_memory")
        if (not isinstance(memory, dict) or not memory.get(part)
                or (isinstance(memory[part], dict) and memory[part].get("omitted_by_packing") is True)):
            return None
        value = memory[part]
        memory[part] = {"omitted_by_packing": True, "sha256": digest(value)}
        return {"path": f"cross_campaign_memory.{part}", "omitted": True,
                "note": "historical advisory prior; source sha256 kept in cross_campaign_memory.source"}
    return step


def _focus_refs(out):
    changes = (_context(out).get("decision_focus") or {}).get("changes")
    if not isinstance(changes, dict) or not (changes.get("added_refs") or changes.get("changed_refs")):
        return None
    before = len(changes.get("added_refs", [])) + len(changes.get("changed_refs", []))
    changes["added_refs"], changes["changed_refs"] = [], []
    changes["refs_omitted_by_packing"] = True
    return {"path": "task_context.decision_focus.changes", "previously_shown": before, "shown": 0,
            "note": "added/changed counts kept; refs are snapshot entries"}


def _detail_catalog(out):
    context = _context(out)
    refs = context.get("detail_refs")
    summary = context.get("summary_ref")
    if not isinstance(refs, list) or len(refs) <= 1:
        return None
    context["detail_refs"] = [summary] if summary else []
    return {"path": "task_context.detail_refs", "previously_shown": len(refs), "shown": len(context["detail_refs"]),
            "note": "every typed ref object still shown in this view stays a valid lookup/citation ref"}


_PROTECTED_EPISODE = {"unresolved_episode", "latest_route_operational_failure"}


def _episodes(keep):
    def step(out):
        episodes = _context(out).get("decision_episode_memory")
        return _trim_collection(
            episodes, keep, "task_context.decision_episode_memory",
            removable=lambda item: not (set(item.get("retention_reasons", [])) & _PROTECTED_EPISODE),
            note="all unresolved and latest operational failures retained; index_ref lists every episode")
    return step


def _row_index(out):
    """Structural: the priority index of the rows not transmitted in full (``trex.llm.row_priority``)."""
    index = _context(out).get("input_row_index")
    return index if _modern(out) and isinstance(index, dict) and isinstance(index.get("rows"), list) else None


def _priority_rows(keep):
    """Structural: keep the protected rows and the ``keep`` highest-priority others in full.

    The rows arrive in priority order, so the head is what stays (not the newest rows).
    A demoted row is never just dropped -- it becomes an exact index entry at the front
    of ``input_row_index`` (it outranks every entry already there); only the index tail
    beyond ``row_priority.INDEX_CAP`` leaves the request, and is counted.
    """
    def step(out):
        from .row_priority import INDEX_CAP, PROTECTED, class_of, index_entry
        context, index = _context(out), _row_index(out)
        rows = context.get("input_rows")
        if index is None or not isinstance(rows, list):
            return None
        others = [r for r in rows if r.get("display_reason") != PROTECTED]
        demote = {id(r) for r in others[keep:]}
        if not demote:
            return None
        new = [r for r in rows if id(r) not in demote]
        entries = [index_entry(r, class_of(r) or "newest") for r in rows if id(r) in demote]
        merged = entries + index["rows"]
        overflow = max(0, len(merged) - INDEX_CAP)
        index["rows"] = merged[:INDEX_CAP]
        index["not_listed"] = (index.get("not_listed") or 0) + overflow
        context["input_rows"] = new
        coverage = context.get("input_row_coverage")
        if isinstance(coverage, dict):
            coverage["shown"] = len(new)
            coverage["packed"] = True
        return {"path": "task_context.input_rows", "previously_shown": len(rows), "shown": len(new),
                "demoted_to_index": len(entries), "index_entries": len(index["rows"]),
                "dropped_from_index_tail": overflow,
                "note": "priority order kept; demoted rows are exact input_row_index entries; protected rows stay "
                        "whole; context_indexes.input_rows pages every row"}
    return step


def _index_cap(keep):
    """Structural: shorten the row index from its tail (lowest priority first); the count is kept."""
    def step(out):
        index = _row_index(out)
        if index is None or len(index["rows"]) <= keep:
            return None
        before = len(index["rows"])
        index["not_listed"] = (index.get("not_listed") or 0) + before - keep
        index["rows"] = index["rows"][:keep]
        return {"path": "task_context.input_row_index", "previously_shown": before, "shown": keep,
                "note": "tail (lowest priority) removed; not_listed counts it; context_indexes.input_rows pages it"}
    return step


def _rows(keep):
    def step(out):
        context = _context(out)
        rows = context.get("input_rows")
        if not isinstance(rows, list) or _row_index(out) is not None:  # structural: _priority_rows instead
            return None
        wrapper = {"items": rows, "total": len(rows)}
        record = _trim_collection(wrapper, keep, "task_context.input_rows",
                                  removable=lambda row: row.get("display_reason") != "active_question_dependency",
                                  note="protected dependency rows retained; coverage.index_ref lists every row")
        if record:
            context["input_rows"] = wrapper["items"]
            coverage = context.get("input_row_coverage")
            if isinstance(coverage, dict):
                coverage["shown"] = len(wrapper["items"])
                coverage["packed"] = True
        return record
    return step


def _groups_recent(out):
    groups = _context(out).get("paired_proton_groups")
    return _trim_collection(groups, 0, "task_context.paired_proton_groups",
                            removable=lambda g: set(g.get("retention_reasons", [])) == {"recent_group"},
                            note="incomplete/active comparisons retained; index_ref lists every group")


def _closed_batches(out):
    context = _context(out)
    tranches = context.get("evaluation_state") or {}
    batches = tranches.get("batches")
    if not isinstance(batches, dict) or not isinstance(batches.get("items"), dict):
        return None
    open_ids = {bid for bid, summary in batches["items"].items() if summary.get("form") != "closed_batch_counts"}
    records = []
    record = _trim_collection(batches, 0, "task_context.evaluation_state.batches",
                              removable=lambda s: s.get("form") == "closed_batch_counts")
    if record:
        records.append(record)
    leases = context.get("leases")
    if isinstance(leases, dict) and isinstance(leases.get("items"), dict):
        keep = {k: v for k, v in leases["items"].items() if k in open_ids}
        if keep != leases["items"]:
            records.append({"path": "task_context.leases", "previously_shown": len(leases["items"]),
                            "shown": len(keep), "total": leases.get("total")})
            leases.update(items=keep, shown=len(keep))
    subjects = context.get("subjects") or {}
    open_rounds = set((tranches.get("barrier") or {}).get("open_round_ids", []))
    for kind, wanted in (("batches", open_ids), ("rounds", open_rounds)):
        collection = subjects.get(kind)
        if isinstance(collection, dict) and isinstance(collection.get("items"), list):
            keep = [ref for ref in collection["items"] if ref.get("local_id") in wanted]
            if keep != collection["items"]:
                records.append({"path": f"task_context.subjects.{kind}", "previously_shown": len(collection["items"]),
                                "shown": len(keep), "total": collection.get("total")})
                collection.update(items=keep, shown=len(keep))
    return records


def _whole_memory(out):
    memory = out.get("cross_campaign_memory")
    if not isinstance(memory, dict) or memory.get("omitted_by_packing"):
        return None
    out["cross_campaign_memory"] = {"omitted_by_packing": True, "source": memory.get("source"),
                                    "presentation_contract": memory.get("presentation_contract")}
    return {"path": "cross_campaign_memory", "omitted": True}


def _list_cap(path_keys, keep, note=None):
    def step(out):
        node = _context(out)
        for key in path_keys[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            return None
        value = node.get(path_keys[-1])
        path = "task_context." + ".".join(path_keys)
        if isinstance(value, list):
            if len(value) <= keep:
                return None
            node[path_keys[-1]] = value[:keep]
            return {"path": path, "previously_shown": len(value), "shown": keep, "note": note}
        return _trim_collection(value, keep, path, note=note)
    return step


#: The action-schema entries the Planner prompt itself cites (stop acts on
#: launches; supported controls and campaign-stop authority). The rest is the Supervisor's.
PLANNER_ACTION_SCHEMA = ("allowed_subject_kinds",)


def _planner_action_schema(out):
    context = _context(out)
    schema = context.get("action_schema")
    if "candidates" in out or not isinstance(schema, dict) or set(schema) <= set(PLANNER_ACTION_SCHEMA):
        return None
    context["action_schema"] = {k: schema[k] for k in PLANNER_ACTION_SCHEMA if k in schema}
    return {"path": "task_context.action_schema", "omitted": sorted(set(schema) - set(PLANNER_ACTION_SCHEMA)),
            "note": "Planner returns cards, not actions"}


def _planner_view(out, role):
    """The Planner's view has no Supervisor decision_instruction and no Supervisor
    action schema; only the schema entries its own prompt cites stay (``PLANNER_ACTION_SCHEMA``).
    When that instruction offers standby launches, the Planner's own standby text takes its place
    (``campaign_runtime.planner_decision_instruction``)."""
    if (role or ("supervisor" if "candidates" in out else "planner")) != "planner":
        return
    from ..execution.campaign_runtime import planner_decision_instruction
    planner_instruction = planner_decision_instruction(_context(out).pop("decision_instruction", None))
    if planner_instruction:
        _context(out)["decision_instruction"] = planner_instruction
    _planner_action_schema(out)


def _card_stubs(executable_only):
    def step(out):
        context = _context(out)
        methods = context.get("methods")
        if not isinstance(methods, dict):
            return None
        changed = 0
        for method in methods.values():
            if not isinstance(method, dict) or method.get("stub") or (executable_only and method.get("executable")):
                continue
            # Only redundant descriptive metadata is reduced. Required inputs,
            # output meanings and every live execution setting stay in place.
            removable = {"mechanism", "knowledge_kind", "source_refs", "card_revision"}
            if not removable.intersection(method):
                continue
            for key in removable:
                method.pop(key, None)
            method["stub"] = True
            changed += 1
        if not changed:
            return None
        return {"path": "task_context.methods", "stubbed": changed,
                "note": "description reduced; exact inputs, output meanings and execution domains kept; source_card_sha256 binds the original card"}
    return step


def _hypotheses(out):
    hypotheses = out.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses or all(h.get("stub") for h in hypotheses):
        return None
    out["hypotheses"] = [{**{key: copy.deepcopy(card[key]) for key in
        ("hypothesis_id", "ref", "intent", "description", "proposals", "comparison_refs",
         "requested_observations", "evidence_refs", "reference_origin") if key in card}, "stub": True}
        for card in hypotheses]
    return {"path": "hypotheses", "stubbed": len(hypotheses),
            "note": "current description, proposals and exact source refs retained"}


def _active_hypothesis_stubs(out):
    """Full active cards (a raw list) become the bounded stub view; full cards stay snapshot rows."""
    from ..decision_context import active_hypothesis_view
    cards = out.get("active_hypotheses")
    if not isinstance(cards, list) or not cards:
        return None
    out["active_hypotheses"] = active_hypothesis_view(cards, _context(out))
    return {"path": "active_hypotheses", "previously_shown": len(cards),
            "shown": out["active_hypotheses"]["shown"], "form": "stubs"}


def _active_hypotheses(keep):
    def step(out):
        return _trim_collection(out.get("active_hypotheses"), keep, "active_hypotheses",
                                note="stubs; full cards via detail_ref / context_indexes.active_questions")
    return step


def _stub_episodes(keep):
    def step(out):
        from ..decision_context import episode_stub
        episodes = _context(out).get("decision_episode_memory")
        if not isinstance(episodes, dict) or not isinstance(episodes.get("items"), list):
            return None
        items = episodes["items"]
        rank = {"unresolved_episode": 0, "latest_route_operational_failure": 1, "recent_episode": 2}
        order = sorted(range(len(items)), key=lambda i: (min([rank.get(r, 3) for r in
                                                              items[i].get("retention_reasons", [])] or [3]), -i))
        kept = sorted(order[:keep])
        new = [items[i] if items[i].get("stub") else episode_stub(items[i]) for i in kept]
        if efficient(_context(out)):
            new = retain_memory([items[i] for i in order], keep, "episode", stub=episode_stub)
        if new == items:
            return None
        episodes.update(items=new, shown=len(new), omitted=episodes.get("total", len(items)) - len(new),
                        stub_form=all(item.get("stub", False) for item in new))
        return {"path": "task_context.decision_episode_memory", "previously_shown": len(items), "shown": len(new),
                "total": episodes.get("total"), "note": (
                    "mandatory compact episodes retained; optional stubs keep detail_ref; index_ref lists every episode"
                    if efficient(_context(out)) else "stubs keep detail_ref; index_ref lists every episode")}
    return step


def _stub_rows(keep):
    def step(out):
        from ..decision_context import protected_rows_first, recount_protected, row_stub
        context = _context(out)
        rows = context.get("input_rows")
        if not isinstance(rows, list) or not rows:
            return None
        # An active_question_dependency row survives every tier, and the coverage
        # counters are recounted from the surviving rows.
        survivors = protected_rows_first(rows, keep)
        new = [row if row.get("stub") else row_stub(row) for row in survivors]
        if new == rows:
            return None
        context["input_rows"] = new
        coverage = context.get("input_row_coverage")
        if isinstance(coverage, dict):
            coverage.update(shown=len(new), packed=True, stub_form=True,
                            **recount_protected(coverage, rows, new))
        return {"path": "task_context.input_rows", "previously_shown": len(rows), "shown": len(new),
                "protected_retained": sum(r.get("display_reason") == "active_question_dependency" for r in new),
                "note": "stubs keep exact refs and metrics; full rows via needs_context_refs; "
                        "active_question_dependency rows are never removed"}
    return step


def _stub_groups(keep):
    def step(out):
        from ..decision_context import group_stub
        groups = _context(out).get("paired_proton_groups")
        if not isinstance(groups, dict) or not isinstance(groups.get("items"), list) or not groups["items"]:
            return None
        items = groups["items"]
        new = [g if g.get("stub") else group_stub(g) for g in items[-keep:]] if keep else []
        if new == items:
            return None
        groups.update(items=new, shown=len(new), omitted=groups.get("total", len(items)) - len(new), stub_form=True)
        return {"path": "task_context.paired_proton_groups", "previously_shown": len(items), "shown": len(new),
                "total": groups.get("total"), "note": "group stubs keep detail_ref; index_ref lists every group"}
    return step


def _stub_questions(keep):
    def step(out):
        from ..decision_context import question_stub
        context = _context(out)
        questions = context.get("active_question_memory")
        if not isinstance(questions, list) or not questions:
            return None
        order = sorted(range(len(questions)),
                       key=lambda i: (questions[i].get("retention_reason") != "pending_execution", -i))
        kept = sorted(order[:keep])
        new = [questions[i] if questions[i].get("stub") else question_stub(questions[i]) for i in kept]
        if efficient(context):
            new = retain_memory([questions[i] for i in order], keep, "question", stub=question_stub)
        if new == questions:
            return None
        context["active_question_memory"] = new
        coverage = context.get("active_question_coverage")
        if isinstance(coverage, dict):
            coverage.update(shown=len(new), omitted=coverage.get("total", len(questions)) - len(new))
        return {"path": "task_context.active_question_memory", "previously_shown": len(questions), "shown": len(new),
                "note": "stubs keep detail_ref; index_ref lists every active question"}
    return step


def _open_batches(keep):
    def step(out):
        from ..decision_context import _batch_counts
        context = _context(out)
        batches = (context.get("evaluation_state") or {}).get("batches")
        if not isinstance(batches, dict) or not isinstance(batches.get("items"), dict):
            return None
        items = batches["items"]
        kept = list(items.items())[-keep:]
        new = {bid: (s if s.get("form") else {**_batch_counts(s), "form": "open_batch_counts"}) for bid, s in kept}
        if new == items:
            return None
        batches.update(items=new, shown=len(new))
        leases = context.get("leases")
        if isinstance(leases, dict) and isinstance(leases.get("items"), dict):
            leases.update(items={k: v for k, v in leases["items"].items() if k in new})
            leases["shown"] = len(leases["items"])
        subjects = (context.get("subjects") or {}).get("batches")
        if isinstance(subjects, dict) and isinstance(subjects.get("items"), list):
            subjects.update(items=[r for r in subjects["items"] if r.get("local_id") in new])
            subjects["shown"] = len(subjects["items"])
        return {"path": "task_context.evaluation_state.batches", "previously_shown": len(items),
                "shown": len(new), "total": batches.get("total"),
                "note": "open batches as counts; the ledger watermark row holds every subject"}
    return step


def _candidates(out):
    from ..decision_context import bounded_text
    candidates = out.get("candidates")
    if not isinstance(candidates, list) or not candidates or all(c.get("compact") for c in candidates):
        return None
    new = []
    for c in candidates:
        compact = {k: c.get(k) for k in ("candidate_id", "subject_ref", "hypothesis_refs", "method_family", "refilter_role",
                                         "config_delta", "parent_result_id", "baseline_result_id",
                                         "requires_parent_pdb",
                                         "intent_contract", "recorded_setup_history")}
        for key in ("hypothesis_refs", "refilter_role", "baseline_result_id"):
            if key not in c:
                compact.pop(key, None)
        if "max_generation_gpu_h_now" in c:
            compact["max_generation_gpu_h_now"] = c["max_generation_gpu_h_now"]
        compact["compact"] = True
        new.append(compact)
    out["candidates"] = new
    return {"path": "candidates", "compacted": len(new), "note": "candidate identity, parameters and contract exact"}


def _core_task_context(out):
    from ..decision_context import core_view
    context = out.get("task_context")
    if not isinstance(context, dict) or (context.get("presentation") or {}).get("form") == "packed_core":
        return None
    before = len(encode(context))
    # Structural: the static block stays in the system prompt in its COMPACT form (tier 19 ran first);
    # the core keeps the body stubs and the static_context marker (core_view passes them on).
    core = deepcopy(core_view(context, supervisor="candidates" in out))
    if context.get("presentation_sha256"):
        core.setdefault("source_presentation_sha256", context["presentation_sha256"])
    core["presentation_sha256"] = digest(core)
    out["task_context"] = core
    return {"path": "task_context", "form": "packed_core", "previous_bytes": before, "bytes": len(encode(core)),
            "note": "whitelisted core: stubs, counts and exact detail/index/static refs"}


def _core_evidence(out):
    evidence = out.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("packed_core"):
        return None
    # Preserve scoped route/family returns and selected execution evidence.
    # invalid_final_health is the same whole-archive layer as family_route_accounting and is
    # constant-size, so the core keeps it too -- otherwise the one signal that says a
    # family's finals are mostly rejected is the first thing dropped under pressure.
    core_collections = {"family_route_accounting", "invalid_final_health", "advisory_observation_summary",
                        "novelty_credit", "structural_label_conflicts", "route_ledger",
                        "execution_realization"}
    keep = {k: v for k, v in evidence.items() if not isinstance(v, (dict, list)) or k in core_collections}
    keep["full_summary_ref"] = (evidence.get("presentation") or {}).get("full_summary_ref")
    # The core drops ``presentation``, so carry the one line that says which denominator
    # each surviving statistic has; a window must never read as the archive.
    scope = (evidence.get("presentation") or {}).get("statistics_scope")
    if scope:
        keep["statistics_scope"] = scope
    keep["packed_core"] = True
    out["evidence"] = keep
    return {"path": "evidence", "form": "scalars_and_scoped_family_execution_evidence",
            "note": "full EvidenceSummary is summary_ref"}


def _core_candidates(out):
    candidates = out.get("candidates")
    if not isinstance(candidates, list) or not candidates or all(c.get("core") for c in candidates):
        return None
    new = []
    def core_contract(contract):
        if not isinstance(contract, dict):
            return contract
        return {"intent": contract.get("intent"),
                "execution_parent_ref": contract.get("execution_parent_ref"),
                "frozen_parent": contract.get("frozen_parent"),
                "frozen_metric_reference": contract.get("frozen_metric_reference"),
                **({"primary_comparison_ref": contract["primary_comparison_ref"]}
                   if "primary_comparison_ref" in contract else {}),
                **({"source_unavailable": contract["source_unavailable"]}
                   if "source_unavailable" in contract else {})}
    for c in candidates:
        contract = c.get("intent_contract") or {}
        new.append({**{k: c.get(k) for k in ("candidate_id", "hypothesis_refs", "method_family", "refilter_role", "config_delta",
                                              "parent_result_id", "baseline_result_id", "subject_ref",
                                              "recorded_setup_history")},
                    "intent_contract": ([core_contract(item) for item in contract]
                                        if isinstance(contract, list) else core_contract(contract)),
                    "core": True})
        if "max_generation_gpu_h_now" in c:
            new[-1]["max_generation_gpu_h_now"] = c["max_generation_gpu_h_now"]
        for key in ("hypothesis_refs", "refilter_role", "baseline_result_id"):
            if key not in c:
                new[-1].pop(key, None)
    out["candidates"] = new
    return {"path": "candidates", "form": "core", "count": len(new),
            "note": ("subject_ref = {archive_id, kind: candidate, local_id: candidate_id}; parent/comparison "
                     "refs exact; supplied baseline preserved; card text in hypotheses")}


def _modern(out):
    context = out.get("task_context")
    return isinstance(context, dict) and modern_reasoning(context.get("profile"))


def _core_hypotheses(out):
    hypotheses = out.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses or all(h.get("core") for h in hypotheses):
        return None
    out["hypotheses"] = [{**{key: copy.deepcopy(card[key]) for key in
        ("hypothesis_id", "ref", "intent", "description", "proposals", "comparison_refs",
         "requested_observations", "evidence_refs", "reference_origin") if key in card},
        "comparison_ref_count": len(card.get("comparison_refs") or []), "core": True}
        for card in hypotheses]
    return {"path": "hypotheses", "form": "core", "count": len(hypotheses)}


#: Structural core_minimum: priority index entries kept (the head of the order).
MODERN_MINIMUM_INDEX_ROWS = 4


def _core_minimum(out):
    """Last resort inside the core: fewest stubs per collection (counts/index refs unchanged)."""
    context = out.get("task_context")
    if not isinstance(context, dict) or (context.get("presentation") or {}).get("form") != "packed_core"\
            or (context.get("presentation") or {}).get("minimum"):
        return None
    from ..decision_context import protected_rows_first, recount_protected
    rows_before = list(context.get("input_rows") or [])
    caps = {"input_rows": 3, "active_question_memory": 2, "previous_rejections": 1}
    if modern_reasoning(context.get("profile")):
        # The structural minimum keeps one stub per collection (every member stays
        # reachable through its index_ref/detail_ref) and one newest active-card stub.
        from ..decision_context import _clip
        caps.update(input_rows=1, active_question_memory=1)
        active = out.get("active_hypotheses")
        if isinstance(active, dict) and isinstance(active.get("items"), list) and active["items"]:
            active["items"] = active["items"][-1:]
            active["shown"] = 1
            active["omitted"] = active.get("total", 1) - 1
    index = _row_index(out)
    if index is not None and len(index["rows"]) > MODERN_MINIMUM_INDEX_ROWS:
        index["not_listed"] = (index.get("not_listed") or 0) + len(index["rows"]) - MODERN_MINIMUM_INDEX_ROWS
        index["rows"] = index["rows"][:MODERN_MINIMUM_INDEX_ROWS]
    for key, keep in caps.items():
        if isinstance(context.get(key), list):
            # The protected set is NOT subject to the general row display cap; re-slicing
            # it would undo what ``protected_rows_first`` just guaranteed. Being retrievable
            # by a lookup is not the same as having been read for this decision, so an open
            # question's exact dependencies survive this tier too. If that does not fit, the ladder continues to ``core_emergency``
            # (``input_rows`` is in its contract) and then to a typed ``context_ceiling``
            # failure -- which is the correct outcome, not a silent decision on partial
            # evidence. The coverage counters below still restate what survived.
            context[key] = (protected_rows_first(context[key], keep)
                            if key == "input_rows" else
                            retain_memory(context[key], keep, "question")
                            if key == "active_question_memory" and efficient(context) else context[key][:keep])
    # Structural: one core plan with its parent_ref stays (index_ref lists every plan); target-frame keeps 0.
    plans_keep = 1 if modern_reasoning(context.get("profile")) else 0
    for key, keep in (("decision_episode_memory", 1), ("paired_proton_groups", 1), ("proton_plans", plans_keep)):
        if isinstance(context.get(key), dict) and isinstance(context[key].get("items"), list):
            context[key]["items"] = (retain_memory(context[key]["items"], keep, "episode")
                if key == "decision_episode_memory" and efficient(context) else context[key]["items"][:keep])
    if isinstance(context.get("input_row_coverage"), dict):
        context["input_row_coverage"].update(shown=len(context.get("input_rows") or []),
                                             **recount_protected(context["input_row_coverage"],
                                                                 rows_before, context.get("input_rows") or []))
    context["presentation"]["minimum"] = True
    context.pop("presentation_sha256", None)
    context["presentation_sha256"] = digest(context)
    proton_cap = 1 if modern_reasoning(context.get("profile")) else 0
    return {"path": "task_context", "form": "packed_core_minimum", "caps": {**caps, "decision_episode_memory": 1,
                                                                          "paired_proton_groups": 1,
                                                                          "proton_plans": proton_cap}}


# Structural only: last-resort reduction after core_minimum. The action contract stays
# whole (snapshot/refs, methods with native domains -- including the Planner's
# shared_native_parameters, which each Complexa variant names -- and omitted-parameter
# initial values, observation protocols, action schema, subjects, open batches/leases,
# Proton plans, candidates); every other member over EMERGENCY_ITEM_BYTES becomes a hash stub.
EMERGENCY_CONTRACT = frozenset({
    "profile", "card_profile", "archive_id", "snapshot_id", "ledger_revision", "ledger_sha256", "summary_ref",
    "subject_watermark", "capability_snapshot_sha256", "method_cards_sha256", "dispatch_slots", "idle_worker_gpus", "standby_requested", "capacity_until_next_decision",
    "current_time_unix", "allocation_remaining_wall_s", "review_scope", "decision_instruction",
    "methods", "shared_native_parameters", "observation_protocols",
    "action_schema", "subjects",
    "evaluation_state", "proton_plans", "input_rows", "batch_conditions", "detail_refs", "presentation", "presentation_sha256",
    "source_presentation_sha256", "context_sha256", "qualification_task"})
EMERGENCY_ITEM_BYTES = 1024
_EMERGENCY_TOP = frozenset({"task_context", "candidates", "context_packing", *LOOKUP_KEYS})
#: Members already in their LAST declared compact form, which the emergency step
#: must therefore not reduce further. ``evidence.family_route_accounting`` is one: its
#: policy row says it is "never replaced by a sha256" because it is the one statistic
#: computed over every archived result, and by this tier it is already the
#: bounded per-family totals. Everything else here is protected by its KEEP disposition.
#: ``hypotheses`` (this tick's cards) is already in its core form here: the Supervisor
#: never ranks candidates without their questions; if they cannot fit, the call fails as
#: context_ceiling, as protected input rows do.
EMERGENCY_KEEP_MEMBERS = frozenset({"evidence.family_route_accounting", "evidence.execution_realization", "task_context.reviewed_priors", "hypotheses", "decision_shared"})


def _emergency_keeps(path, value) -> bool:
    """Does the declared retention policy forbid reducing ``path`` any further?

    A byte threshold with only the hand-written ``EMERGENCY_CONTRACT`` as protection
    would let the last packing step destroy whole-archive ``family_route_accounting``
    totals and ``statistics_scope`` labels (that list omits
    ``task_context.success_hierarchy`` and the whole ``evidence`` member). The declared
    KEEP members must survive, so ``_core_emergency`` consults the retention table, the
    single source of truth, instead of duplicating it.
    """
    from .retention_policy import KEEP, classify
    if path in EMERGENCY_KEEP_MEMBERS:
        return True
    rule = classify(path, value)
    return rule is not None and rule.disposition == KEEP


def _hash_stub(value):
    return {"omitted_by_packing": True, "sha256": digest(value), "bytes": len(encode(value))}


def _core_emergency(out):
    context = out.get("task_context")
    presentation = (context or {}).get("presentation") if isinstance(context, dict) else None
    if (not isinstance(context, dict) or not modern_reasoning(context.get("profile"))
            or not isinstance(presentation, dict) or presentation.get("form") != "packed_core"
            or presentation.get("emergency")):
        return None
    from .retention_policy import CLASSIFIED_CONTAINERS
    stubbed, kept_by_policy = [], []

    def reducible(container, key, path):
        value = container[key]
        if not isinstance(value, (dict, list)) or len(encode(value)) <= EMERGENCY_ITEM_BYTES:
            return False
        if _emergency_keeps(path, value):
            kept_by_policy.append(path)
            return False
        return True

    for key in sorted(context):
        if efficient(context) and key in {"decision_episode_memory", "active_question_memory"}:
            continue
        if key in EMERGENCY_CONTRACT:
            continue
        if reducible(context, key, "task_context." + key):
            context[key] = _hash_stub(context[key])
            stubbed.append("task_context." + key)
    for cap in (context.get("methods") or {}).values():
        if isinstance(cap, dict) and cap.get("receipt_notes") is not None:
            cap["receipt_notes"] = _hash_stub(cap["receipt_notes"])
    for key in sorted(out):
        if key in _EMERGENCY_TOP:
            continue
        value = out[key]
        # A container the table classifies member-by-member is descended into, so a
        # KEEP member inside it is not destroyed by stubbing the whole container. `evidence`
        # is the case that matters: execution evidence and statistics_scope are
        # KEEP and family_route_accounting is already in its final totals form.
        if key in CLASSIFIED_CONTAINERS and isinstance(value, dict):
            for inner in sorted(value):
                if reducible(value, inner, f"{key}.{inner}"):
                    value[inner] = _hash_stub(value[inner])
                    stubbed.append(f"{key}.{inner}")
            continue
        if reducible(out, key, key):
            out[key] = _hash_stub(value)
            stubbed.append(key)
    presentation["emergency"] = True
    presentation["emergency_meaning"] = ("Last-resort reduction: the action contract and every KEEP member of the "
                                         "declared retention policy are shown whole; other omitted members are hash "
                                         "stubs of the same snapshot (summary_ref, context_indexes and "
                                         "static_context_refs stay requestable). Omitted is not negative evidence. "
                                         "If the request still does not fit, the call fails as context_ceiling "
                                         "rather than proceeding on reduced evidence.")
    return {"path": "task_context", "form": "packed_core_emergency", "stubbed": stubbed,
            "kept_by_retention_policy": sorted(set(kept_by_policy))}


# Reduction implementations. The ORDER is not defined here: ``retention_policy.POLICY``
# declares, per key path, which of these forms that key may take and at which tier, and
# ``ordered_steps`` turns the table into the packing order. A reduction nothing declares,
# or a declared reduction with no implementation, is an import-time error.
STEP_IMPLEMENTATIONS = {
    "evidence_summaries_4": _evidence_summaries(4),
    "memory_contextual": _memory_part("contextual_design_memory"),
    "evidence_summaries_0": _evidence_summaries(0),
    "active_hypothesis_stubs": _active_hypothesis_stubs,
    "focus_refs": _focus_refs,
    "detail_catalog": _detail_catalog,
    "recent_episodes_4": _episodes(4),
    "recent_episodes_0": _episodes(0),
    "stream_rows_8": _rows(8),
    "stream_rows_0": _rows(0),
    "recent_groups": _groups_recent,
    "closed_batches": _closed_batches,
    "memory_whole": _whole_memory,
    "rejections_2": _list_cap(("previous_rejections",), 2),
    "proton_plans_4": _list_cap(("proton_plans",), 4),
    "admissions_4": _list_cap(("parent_supply", "admissions"), 4),
    "registry_items_4": _list_cap(("parent_supply", "unavailable_registry_items"), 4),
    "registry_parents_4": _list_cap(("parent_supply", "parents"), 4),
    "static_compact": _static_compact,
    "priority_rows_8": _priority_rows(8),
    "priority_rows_0": _priority_rows(0),
    "row_index_16": _index_cap(16),
    "planner_action_schema": _planner_action_schema,
    "nonexecutable_cards": _card_stubs(True),
    "hypotheses": _hypotheses,
    "active_hypotheses_8": _active_hypotheses(8),
    "episode_stubs_8": _stub_episodes(8),
    "row_stubs_12": _stub_rows(12),
    "group_stubs_4": _stub_groups(4),
    "question_stubs_8": _stub_questions(8),
    "open_batches_8": _open_batches(8),
    "candidates": _candidates,
    "all_cards": _card_stubs(False),
    "row_stubs_8": _stub_rows(8),
    "episode_stubs_4": _stub_episodes(4),
    "question_stubs_4": _stub_questions(4),
    "active_hypotheses_4": _active_hypotheses(4),
    "core_evidence": _core_evidence,
    "core_candidates": _core_candidates,
    "core_hypotheses": _core_hypotheses,
    "core_task_context": _core_task_context,
    "active_hypotheses_2": _active_hypotheses(2),
    "core_minimum": _core_minimum,
    "core_emergency": _core_emergency,
}
#: Declared packing order (tiers 1..39 from the table, then the two last-resort steps).
STEPS = retention_policy.ordered_steps(STEP_IMPLEMENTATIONS)
#: How many declared tiers run before the last resort.
DECLARED_TIERS = len(STEPS) - len(retention_policy.LAST_RESORT)
#: Declared tier of each step (the block pass records it beside the block that ran it).
STEP_TIERS = {name: tier for tier, (name, _) in enumerate(STEPS, start=1)}


def _recount_transmitted(out):
    """State the coverage of what was actually TRANSMITTED, beside the selection one.

    ``selection_receipt`` (and its ``route_coverage``) is computed when the 16 working rows
    are chosen, before any packing, so it can overstate the request (e.g. one row
    transmitted with ``route_coverage.shown=8``). The selection receipt keeps its values and
    is labelled as selection-stage; this block is recomputed from the surviving members every
    time the ladder changes them, so the two are never confused.
    """
    from ..decision_context import PROTECTED_ROW_REASON
    from ..diagnostic_view import refresh
    context = _context(out)
    if not isinstance(context, dict):
        return
    rows = context.get("input_rows") or []
    from ..decision_context import BATCH_CONDITIONS, batch_conditions
    if isinstance(context.get(BATCH_CONDITIONS), dict):
        # Conditions leave with the last shown row of their batch; the others are literal.
        kept = batch_conditions(rows if isinstance(rows, list) else [], context[BATCH_CONDITIONS])
        if kept:
            context[BATCH_CONDITIONS] = kept
        else:
            context.pop(BATCH_CONDITIONS)
    coverage = context.get("input_row_coverage")
    if isinstance(coverage, dict) and isinstance(rows, list):
        receipt = coverage.get("selection_receipt")
        if isinstance(receipt, dict):
            receipt["stage"] = "selection_before_packing"
            receipt["superseded_for_transmission_by"] = "task_context.input_row_coverage.transmitted"
        routes = {((r.get("bins") or {}).get("refilter_source_family") or r.get("family"),
                   (r.get("bins") or {}).get("observation_profile") or r.get("observation_profile"))
                  for r in rows if isinstance(r, dict)}
        coverage["transmitted"] = {
            "input_rows": len(rows),
            "protected_shown": sum(isinstance(r, dict) and r.get("display_reason") == PROTECTED_ROW_REASON
                                   for r in rows),
            "distinct_routes_shown": len(routes),
            "route_known_total": ((receipt or {}).get("route_coverage") or {}).get("known_total"),
            "basis": ("recomputed from the rows in THIS request; a stubbed row carries family and "
                      "observation_profile, so the route key is coarser than the selection-stage one. "
                      "selection_receipt describes the selection, not the transmission.")}
        index = _row_index(out)
        if index is not None:
            from .row_priority import class_counts
            coverage["transmitted"]["index_entries"] = len(index["rows"])
            priority = coverage.get("priority")
            if isinstance(priority, dict):
                priority.update(transmitted=class_counts(rows, index["rows"]), index_entries=len(index["rows"]),
                                not_listed=index.get("not_listed"))
    for key, field in (("active_question_memory", "active_question_coverage"),
                       ("previous_rejections", "previous_rejections_coverage")):
        items, cov = context.get(key), context.get(field)
        if not isinstance(cov, dict):
            continue
        shown = len(items) if isinstance(items, list) else (
            len(items.get("items")) if isinstance(items, dict) and isinstance(items.get("items"), list) else None)
        if shown is None:
            continue
        cov["shown"] = shown
        if isinstance(cov.get("total"), int):
            cov["omitted"] = max(0, cov["total"] - shown)
        cov["counts_describe"] = "this request, recomputed after packing"
    refresh(out)


def _restate_presentation(out, before):
    """A changed task_context restates the hash of what is transmitted (KEEP, recomputed)."""
    context = out.get("task_context")
    if isinstance(context, dict) and "presentation_sha256" in context and digest(context) != before:
        context.setdefault("source_presentation_sha256", context.pop("presentation_sha256"))
        context.pop("presentation_sha256", None)
        context["presentation_sha256"] = digest(context)


def _fresh(body, system_prompt, role=None):
    """A packing state for ``body``: structural bodies leave the static members in the system prompt."""
    out = _Request(copy.deepcopy(body), system_prompt)
    for key in ("task_context", "evidence", "candidates", "hypotheses", "active_hypotheses",
                "observation_proposals", "observation_inputs"):
        if isinstance(out.get(key), (dict, list)):
            out[key] = deepcopy(out[key])
    before = digest(out.get("task_context")) if isinstance(out.get("task_context"), dict) else None
    if isinstance(out.get("task_context"), dict):
        from ..target_context_view import normalize_context
        from ..method_view import merge_method_view
        out["task_context"] = normalize_context(merge_method_view(out["task_context"]))
        from ..campaign_objective import goal_for_prompt
        if "goal" in out["task_context"]:
            out["task_context"]["goal"] = goal_for_prompt(out["task_context"]["goal"])
        from ..prior_claims import normalize_prior_claims
        if "reviewed_priors" in out["task_context"]:
            out["task_context"]["reviewed_priors"] = normalize_prior_claims(out["task_context"]["reviewed_priors"],
            goal_ids=[goal["id"] for goal in (out["task_context"].get("goal") or {}).get("secondary_goals", [])])
    # Only explicitly identified method metadata lookups receive a display copy;
    # exact source refs/hashes remain bound by the lookup projection receipt.
    from ..method_lookup_view import project_expansions
    out.update(project_expansions(out))
    _planner_view(out, role)
    _split_static(out)
    from ..goal_working_view import select
    if select(out):
        _recount_transmitted(out)
    from ..diagnostic_view import refresh
    refresh(out)
    _restate_presentation(out, before)
    return out


def _text_sha256(text) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def _fit_diagnostic_navigation(out, max_bytes):
    """A derived index must not displace facts or create a new overflow gate.

    Each tier regenerates the index. Include it only if the request fits with it;
    otherwise test the same tier without it before reducing any source evidence.
    This is a layout audit, not a change to scientific diagnostic retention.
    """
    if "diagnostics" not in out:
        return
    size = _request_size(out)
    index = out["diagnostics"]
    shown = size <= max_bytes
    out.diagnostic_navigation = {"profile": index["profile"],
        "status": "shown" if shown else "omitted_for_budget",
        "index_json_bytes": len(encode(index).encode()),
        "source_facts_reduced_for_index": False}
    if not shown:
        out.pop("diagnostics")


def layout(out, payload) -> dict:
    """Receipt of the request layout: whole-request, system and body bytes and the static block."""
    system = system_prompt_of(out)
    static = getattr(out, "static", None)
    return {"profile": PROFILE, "retention_policy": RETENTION_PROFILE,
            "request_bytes": request_bytes(system, payload), "system_bytes": len(system.encode()),
            "body_bytes": len(payload.encode()), "system_sha256": _text_sha256(system),
            "base_system_sha256": _text_sha256(getattr(out, "base_system", "")),
            "static": None if not static else {"profile": STATIC_PROFILE, "form": out.static_form,
                                               "sha256": digest(json.loads(encode(static))), "bytes": len(encode(static))},
            "limits": context_limits(profile_of(out)),
            **({"diagnostic_navigation": out.diagnostic_navigation}
               if hasattr(out, "diagnostic_navigation") else {}),
            "accounting": "max_request_bytes covers system + body together (transmitted, JSON-escaped)"}


def _block_bytes(out, block):
    from . import context_blocks
    return context_blocks.measure(system_prompt_of(out), out)["blocks"][block]["bytes"]


def _block_pass(out, role=None):
    """Bring each block of a campaign request within its budget (``trex.llm.context_blocks``).

    Each block runs only its own declared reductions, in its declared order, and only while it is
    over budget; a block with no reduction left stays over budget and is reported, never cut further
    here. The whole-request ceiling is still enforced afterwards by the retention ladder.
    """
    from . import context_blocks
    if not _modern(out):
        return None
    role = role or ("supervisor" if "candidates" in out else "planner")
    total_kb = _context(out).get("context_budget_kb") or context_blocks.DEFAULT_TOTAL_KB
    limits = context_blocks.budgets(role, total_kb)
    before = context_blocks.measure(system_prompt_of(out), out)
    reductions = []
    for block in context_blocks.BLOCKS:
        for name in context_blocks.BLOCK_STEPS[block]:
            if _block_bytes(out, block) <= limits[block]:
                break
            previous = digest(out.get("task_context")) if isinstance(out.get("task_context"), dict) else None
            record = STEP_IMPLEMENTATIONS[name](out)
            if not record:
                continue
            for item in (record if isinstance(record, list) else [record]):
                reductions.append({"block": block, "step": name, "tier": STEP_TIERS[name], **item})
            _recount_transmitted(out)
            _restate_presentation(out, previous)
    after = context_blocks.measure(system_prompt_of(out), out)
    return {"profile": "five_block_context", "role": role, "total_kb": total_kb, "budgets": limits,
            "before": context_blocks.summary(before), "after": context_blocks.summary(after),
            "dynamic_bytes": {"before": before["dynamic_bytes"], "after": after["dynamic_bytes"]},
            "reductions": reductions,
            "over_budget": [b for b in context_blocks.BLOCKS if after["blocks"][b]["bytes"] > limits[b]],
            **({"unassigned": after["unassigned"]} if after.get("unassigned") else {})}


def _pack_unshared(body, system_prompt, max_bytes, role=None):
    out = _fresh(body, system_prompt, role)
    _fit_diagnostic_navigation(out, max_bytes)
    unpacked_bytes = _request_size(out)
    blocks = _block_pass(out, role)  # per-block budgets before the whole-request ladder
    reduced = bool(blocks and blocks["reductions"])
    if reduced:
        _fit_diagnostic_navigation(out, max_bytes)
    payload = encode(out)
    original_bytes = _request_size(out)
    # Declared-policy conformance is reported whether or not the body needs reducing:
    # an unclassified key is a packing-policy gap, not a size problem.
    unclassified = retention_policy.unclassified(out)
    if (original_bytes <= max_bytes and not reduced
            and not (unclassified and isinstance(out.get("task_context"), dict))):
        receipt = {"changed": False, "request_bytes": original_bytes, "max_request_bytes": max_bytes,
                   "layout": layout(out, payload), **({"blocks": blocks} if blocks else {})}
        if unclassified:  # not a request envelope: audit only, there is nothing to stamp
            receipt["unclassified_paths"] = unclassified[:32]
        return out, payload, receipt
    if original_bytes <= max_bytes and not reduced:
        # The body fits, but a member reached the request with no
        # declared retention rule. Stamp it into the transmitted body too -- the audit
        # alone is not "the model sees it" -- and only fall through to the ladder if
        # that stamp is what pushed the request over the ceiling.
        out["context_packing"] = {"profile": PROFILE, "changed": False, "retention_policy": RETENTION_PROFILE,
                                  "unclassified_paths": unclassified[:32],
                                  "meaning": "These members reached the request without a declared retention "
                                             "rule; treat their presence, not their size, as the signal."}
        _fit_diagnostic_navigation(out, max_bytes)
        stamped = encode(out)
        stamped_bytes = _request_size(out)
        if stamped_bytes <= max_bytes:
            return out, stamped, {"changed": False, "request_bytes": stamped_bytes, "max_request_bytes": max_bytes,
                                  "unclassified_paths": unclassified[:32], "layout": layout(out, stamped),
                                  **({"blocks": blocks} if blocks else {})}
        out = _fresh(body, system_prompt, role)
        _fit_diagnostic_navigation(out, max_bytes)
        original_bytes = stamped_bytes
    summary_ref = out.get("task_context", {}).get("summary_ref") if isinstance(out.get("task_context"), dict) else None
    if not summary_ref:
        raise ValueError("Oversized context has no frozen summary reference")
    receipt = {"profile": PROFILE, "changed": True, "retention_policy": RETENTION_PROFILE,
        "original_body_sha256": digest(body), "original_request_bytes": unpacked_bytes if reduced else original_bytes,
        "max_request_bytes": max_bytes, "lookup_bytes_fixed": lookup_cost(out, system_prompt),
        "omissions": [dict(r) for r in blocks["reductions"]] if reduced else [],
        **({"blocks": blocks} if blocks else {}), "full_summary_ref": summary_ref,
        "meaning": "Omitted presentation is not negative evidence; request the frozen summary, a detail_ref or "
                   "an index_ref page. Identities, metrics, action contracts and lookup rows are unchanged."}
    # The transmitted receipt names each reduction; the full receipt (paths, counts,
    # notes) is returned to the caller's usage audit.
    # The transmitted receipt states the request size the ladder started from only when the
    # ladder runs; a block-pass-only stamp carries no byte count (it would include the optional
    # navigation index, which must never change other transmitted facts).
    shown = {"profile": PROFILE, "changed": True, "retention_policy": RETENTION_PROFILE,
             **({} if reduced else {"original_request_bytes": original_bytes}),
             "full_summary_ref": summary_ref,
             "steps_applied": len({r["step"] for r in blocks["reductions"]}) if reduced else 0,
             "last_step": blocks["reductions"][-1]["step"] if reduced else None,
             **({"blocks_reduced": sorted({r["block"] for r in blocks["reductions"]})} if reduced else {}),
             "meaning": "Reduced presentation (stub/shown/total markers) in the form trex.llm.retention_policy "
                        "declares for each key; omitted is not negative evidence."}
    if _modern(out):  # dedup (structural): the KEEP member task_context.summary_ref is the same ref
        shown.pop("full_summary_ref")
        shown["full_summary"] = "task_context.summary_ref"
    if unclassified:
        # Fail loud, not silent: the model and the audit both see that a member reached
        # the request without a declared retention rule.
        shown["unclassified_paths"] = unclassified[:32]
        receipt["unclassified_paths"] = unclassified
    out["context_packing"] = shown
    if reduced:  # the block pass alone may already fit the ceiling
        _recount_transmitted(out)
        _fit_diagnostic_navigation(out, max_bytes)
        payload = encode(out)
        size = _request_size(out)
        if size <= max_bytes:
            return out, payload, {**receipt, "transmitted_receipt": shown, "request_bytes": size,
                                  "transmitted_sha256": digest(json.loads(encode(out))), "layout": layout(out, payload)}
    for tier, (name, step) in enumerate(STEPS, start=1):
        before = digest(out.get("task_context")) if isinstance(out.get("task_context"), dict) else None
        record = step(out)
        if not record:
            continue
        shown.setdefault("original_request_bytes", original_bytes)
        shown["last_step"] = name
        shown["last_tier"] = tier
        shown["last_resort"] = name in retention_policy.LAST_RESORT
        for item in (record if isinstance(record, list) else [record]):
            receipt["omissions"].append({"step": name, "tier": tier, **item})
        shown["steps_applied"] = len({o["step"] for o in receipt["omissions"]})  # block pass + ladder, once each
        _recount_transmitted(out)  # Before the presentation hash, after every reduction
        _restate_presentation(out, before)
        _fit_diagnostic_navigation(out, max_bytes)
        payload = encode(out)
        size = _request_size(out)
        if size <= max_bytes:
            return out, payload, {**receipt, "transmitted_receipt": shown, "request_bytes": size,
                                  "transmitted_sha256": digest(json.loads(encode(out))), "layout": layout(out, payload)}
    raise ValueError("Mandatory context exceeds byte ceiling after explicit summary packing "
                     f"(minimum {_request_size(out)} > {max_bytes} bytes; "
                     f"{DECLARED_TIERS} declared retention tiers plus "
                     f"{len(retention_policy.LAST_RESORT)} last-resort steps applied"
                     + (f"; unclassified keys: {unclassified[:8]}" if unclassified else "") + ")")


def _share_parent_facts(out, payload, receipt):
    """Share parent facts after row selection; packers always inspect complete rows."""
    if not _modern(out):
        return out, payload, receipt
    from .decision_sharing import expand, present
    candidate, sharing = present(expand(out))
    changes = [change for change in sharing.get("changes", [])
               if change["source"].startswith("input:evidence.execution_realization.work_records.parents.")]
    if not changes:
        return out, payload, receipt
    _restate_presentation(candidate, digest(out.get("task_context")))
    size = _request_size(candidate)
    if size >= receipt["request_bytes"]:
        return out, payload, receipt
    payload = encode(candidate)
    return candidate, payload, {**receipt, "changed": True, "request_bytes": size,
        "transmitted_sha256": digest(json.loads(payload)), "layout": layout(candidate, payload),
        "parent_fact_sharing": {"changes": changes,
            "saved_transmitted_bytes": receipt["request_bytes"] - size,
            "meaning": "Exact parent facts shared only after row selection; validation restores both owning fields."}}


def _pack(body, system_prompt, max_bytes, role=None):
    """Remove exact decision-value duplicates before budget selection."""
    from .decision_sharing import present
    prepared, sharing = present(body, share_parents=False) if _modern(body) else (body, {})
    original_size = request_bytes(system_prompt, encode(body))
    prepared_size = request_bytes(system_prompt, encode(prepared))
    if not sharing or prepared_size >= original_size:
        prepared, sharing = body, {}
    out, payload, receipt = _pack_unshared(prepared, system_prompt, max_bytes, role)
    if sharing:
        receipt = {**receipt, "changed": True, "decision_value_sharing": {
            "changes": sharing["changes"], "before_budget_request_bytes": original_size,
            "shared_before_budget_request_bytes": prepared_size,
            "saved_before_budget_bytes": original_size - prepared_size,
            "meaning": "Exact values shared before budget selection; canonical validation restores their owning fields."}}
    from ..context_profiles import uses_evidence_links
    if not uses_evidence_links(out.get("task_context") or {}):
        return _share_parent_facts(out, payload, receipt)
    from .. import memory_presentation, row_presentation, goal_presentation
    for name, renderer in (("memory_text_sharing", memory_presentation),
                           ("row_bin_sharing", row_presentation),
                           ("goal_returns_tables", goal_presentation)):
        candidate = copy.deepcopy(out)
        before = digest(candidate.get("task_context"))
        changes = renderer.compact(candidate)
        if not changes:
            continue
        if name == "row_bin_sharing":
            changes = {**changes, "keys": [(key) for key in changes["keys"]]}
        _restate_presentation(candidate, before)
        size = _request_size(candidate)
        if size < receipt["request_bytes"]:
            saved = receipt["request_bytes"] - size
            out, payload = candidate, encode(candidate)
            receipt = {**receipt, "changed": True, "request_bytes": size,
                       "transmitted_sha256": digest(json.loads(encode(out))), "layout": layout(out, payload),
                       name: {"profile": renderer.PROFILE, "changes": changes,
                           "saved_transmitted_bytes": saved,
                           "meaning": "Exact presentation sharing; per-record facts, identity and origin retained."}}
    return _share_parent_facts(out, payload, receipt)


def max_request_bytes_for(body) -> int:
    """The whole-request ceiling of the profile ``body`` declares (structural 270,000; else 200,000)."""
    return context_limits(profile_of(body))["max_request_bytes"]


def pack(body, system_prompt, *, max_bytes=None, role=None):
    """Keep action contracts, lookup results and every protected item addressable.

    The reduction order is the one ``retention_policy.POLICY`` declares per key:
    optional summaries first, then unprotected history, then (structural) the static block,
    then the per-design rows, then protected items reduced to stubs that keep their
    exact refs, then the declared core; ``LAST_RESORT`` runs only if the fully
    table-compacted core still does not fit. Mandatory overflow fails before a provider
    call; splitting arbitrary evidence rows would invalidate row hashes, so lookup rows
    are never altered.

    Returns ``(payload, receipt)``; ``receipt["request_bytes"]`` is the WHOLE request
    (system prompt including any STATIC CONTEXT block, plus this payload). A caller that
    transmits must use ``pack_request``, which also returns that system prompt.
    """
    _, payload, receipt = _pack(body, system_prompt, max_request_bytes_for(body) if max_bytes is None else max_bytes,
                                role)
    return payload, receipt


def pack_request(body, system_prompt, *, max_bytes=None, role=None) -> dict:
    """``pack`` plus what transmission and validation need.

    ``system``: the system prompt to send (base + STATIC CONTEXT for structural, else the base);
    ``payload``: the user message; ``validation_payload``: the effective input (payload
    with the static members back at their paths) that citation checks resolve against.
    """
    started = time.perf_counter()
    out, payload, receipt = _pack(body, system_prompt, max_request_bytes_for(body) if max_bytes is None else max_bytes,
                                  role)
    request = {"system": system_prompt_of(out), "payload": payload, "receipt": receipt,
               "validation_payload": effective_payload(out)}
    if receipt.get("goal_returns_tables") or "decision_shared" in out:
        # Citation checking needs the paths the model actually saw as well as
        # the lossless reconstruction. Dependency checks retain the latter.
        request["wire_validation_payload"] = effective_payload(
            out, expand_goal_tables=False, expand_decision_values=False)
    from ..context_profiles import efficient, uses_explicit_explanation
    context = body.get("task_context") or {}
    from ..reference_transport import enabled as aliases_enabled
    if aliases_enabled(context) and getattr(out, "static", None):
        request["static_components"] = {"base_system": out.base_system,
            "static": copy.deepcopy(out.static), "form": out.static_form}
    if efficient(context) or uses_explicit_explanation(context.get("output_profile")):
        from ..evidence_exposure import inventory
        request["evidence_exposure"] = inventory(request, source_expansions=body.get("context_expansions") or ())
        receipt["packing_and_inventory_elapsed_s"] = time.perf_counter() - started
    return request
