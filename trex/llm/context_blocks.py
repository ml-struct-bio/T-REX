"""Five-block LLM decision context.

The request of role q at decision t is C = S + L + W + E + A:

* S static: the system prompt and the run's contract (method contracts and descriptions, action
  schema, success hierarchy, legends, target facts). Never budget-reduced beyond the
  declared static tiers; its sha256 is stable per role within a run.
* L long-term: whole-run aggregates (route table, family table, lineage returns, supply
  signals, advisory/novelty/objective aggregates, campaign scalars).
* W short-term: what happened recently (design rows and their index, decision episodes,
  decision focus, the recent wall-clock window).
* E episodic: open hypotheses and questions, rejection receipts.
* A active: open batches, leases, subjects, parent supply, observations in flight,
  candidates under review, snapshot identity.

Two levels of limits:

* hard limits (``trex.llm.context_limits``; spec-bound transport ceiling and full-row cap);
* the design caps and budgets of this module, always within the hard limits: row caps
  (``CAPS``) and byte budgets for the dynamic blocks L+W+E+A (``budgets``). The default
  dynamic total is 100 KB (60/180 KB are ablations). S is outside that total with
  its own 64 KB target (above it the declared COMPACT static form is sent): measured system
  prompts plus static contracts are 41-64 KB, so a 100 KB
  budget over the whole request would leave no room for design rows.

``measure`` states, per block, bytes, estimated tokens, members and sha256; the packer
records it for every call (``trex.llm.context_packing``).
"""
from __future__ import annotations
from copy import deepcopy

import hashlib
import json
import re
from functools import lru_cache

from ..structure_summary import REQUEST_KEY as STRUCTURE_SUMMARY_REQUEST

BLOCKS = ("S", "L", "W", "E", "A")
DYNAMIC = ("L", "W", "E", "A")
#: Row caps (N/M/K = 8/8/8; 4/8/16 are ablations): full design rows (protected rows that an
#: open question depends on always stay whole), one-line index rows, recent decision episodes
#: (unresolved work and each route's latest failure are kept besides), open questions and active
#: hypotheses, route-table rows (the rest counted and summed). Closed outcomes are the closed
#: decision episodes with their outcome counts; assessment memory keeps its own switch.
CAPS = {"full_rows": 8, "index_rows": 24, "recent_decisions": 8, "open_questions": 8, "routes": 24}
DEFAULT_TOTAL_KB = 100
#: Measured transmitted bytes per token (medians over archived campaign requests: Claude CLI 2.21,
#: Qwen 2.82).
BYTES_PER_TOKEN = {"claude": 2.2, "qwen": 2.8}
#: Input windows (tokens) used when the campaign states none: Claude 200,000 (the standard window;
#: the CLI reports more for some models); the local Qwen server's own default max_model_len.
DEFAULT_WINDOW_TOKENS = {"claude": 200000, "qwen": 65536}
PREFLIGHT_FRACTION = 0.9
SAFETY_MARGIN_TOKENS = 256
#: Byte targets at the default total (dynamic L+W+E+A = 100,000 B per role). S has its own target:
#: above it the declared COMPACT static form is sent. Measured on 64 archived requests of eight
#: campaign runs with the CAPS and every reduction below applied (the full content in its
#: most compact form): dynamic median 111-120 KB, p90 122-132 KB; S 53-58 KB. A block that stays
#: over its target after its reductions is reported (``over_budget``), never cut below the CAPS.
BUDGETS = {"planner": {"S": 64000, "L": 40000, "W": 34000, "E": 12000, "A": 14000},
           "supervisor": {"S": 64000, "L": 40000, "W": 34000, "E": 6000, "A": 20000}}
#: Declared reductions per block: existing packer steps (``context_packing.STEP_IMPLEMENTATIONS``),
#: run in this order and only while the block is over its target. Only forms that keep the CAPS
#: content are listed (catalog digest, decision episodes as one-line outcomes, question and
#: hypothesis stubs with exact refs, grouped rejections, closed-batch counts, supply lists): open
#: batches, leases and the candidates/hypotheses under review (A) are never reduced here. Cuts
#: below the CAPS remain the retention ladder's, at the whole-request ceiling only. All 8
#: rejection groups stay in E; ``rejections_2`` is the ladder's (tier 14) only.
BLOCK_STEPS = {
    "S": ("static_compact", "planner_action_schema", "nonexecutable_cards"),
    "L": (),
    "W": ("detail_catalog", "focus_refs", "episode_stubs_8"),
    "E": ("active_hypothesis_stubs", "question_stubs_8", "active_hypotheses_8"),
    "A": ("closed_batches", "admissions_4", "registry_items_4", "registry_parents_4", "proton_plans_4",
          "recent_groups", "group_stubs_4"),
}


def budgets(role: str, total_kb: int | float | None = None) -> dict:
    """Per-block byte budgets of ``role``; the dynamic blocks scale with ``total_kb`` (S does not)."""
    base = BUDGETS[role]
    scale = (total_kb or DEFAULT_TOTAL_KB) / DEFAULT_TOTAL_KB
    return {block: (value if block == "S" else int(value * scale)) for block, value in base.items()}

_S_TASK = frozenset({
    "profile", "card_profile", "context_efficiency_profile", "output_profile", "reference_profile", "goal",
    "target", "generation_conditioning", "success_hierarchy", "qualification_task", "decision_instruction",
    "review_scope", "methods", "capabilities", "method_cards", "action_schema", "reviewed_priors", "observation_protocols",
    "shared_native_parameters", "static_context", "presentation",
    "context_scope_lookup", "goal_table_legend", "goal_detail_selection", "resolved_evaluation_policy",
    "context_budget_kb"})
_S_EVIDENCE = frozenset({"presentation", "statistics_scope",
                         "strategy_axis_outcome_semantics", "allocation_objective", "allocation_cost_scope"})
_L_TASK = frozenset({"lineage_return_summaries", "supply_signals", "parent_history_coverage", "utilization",
                     "llm_budget", "ph_tau"})
_W_TASK = frozenset({"input_rows", "input_row_index", "input_row_coverage", "detail_refs", "decision_focus",
                     "decision_episode_memory"})
_E_TASK = frozenset({"active_question_memory", "active_question_coverage", "previous_rejections",
                     "previous_rejections_coverage"})
_TOP = {"planner_assessment": "L", "available_families_this_cluster": "S", "question": "S", "cross_campaign_memory": "L",
        "active_hypotheses": "E", "decision_shared": "L", "candidates": "A", "hypotheses": "A", "observation_proposals": "A", "observation_inputs": "A"}
#: Request members that are protocol, not context: the packing receipt, the derived
#: navigation index and the lookup dialogue (its own reserve in the hard limits).
PROTOCOL = frozenset({"context_packing", "diagnostics", "context_expansions", "context_pages",
                      "context_dependency_evidence", "context_scope_results", "context_structure_summaries",
                      "context_lookup_rounds_remaining", "context_lookup_refused"})
#: The lookup request keys of a model reply, in the order the dialogue reads them. The one
#: definition: the Planner reply parser and ``lookup_dialogue`` import it.
LOOKUP_REQUEST_KEYS = ("needs_context_scopes", "needs_context_pages", STRUCTURE_SUMMARY_REQUEST, "needs_context_refs")
#: Evidence scalars of the recent window belong to W; every other evidence member is L.
_W_EVIDENCE_MARKERS = ("recent", "last_3_ticks", "since_last")


@lru_cache(maxsize=1)
def _recent_window_name():
    """The modern-reasoning view's renamed recent-window scalars (``*_last<N>h``, ``*_last<N>_records``), read
    from the one rename map (``decision_context.RECENT_WINDOW_NAMES``; ``{w}`` is the window suffix)."""
    from ..decision_context import RECENT_WINDOW_NAMES
    window = r"last[0-9.]+(?:h|_records)"
    return re.compile("|".join(re.escape(name).replace(re.escape("{w}"), window) for name in RECENT_WINDOW_NAMES))


def block_of(path: str) -> str | None:
    """The block of a request member path (``task_context.X``, ``evidence.X`` or a top-level key)."""
    head, _, tail = path.partition(".")
    if not tail:
        if head in PROTOCOL:
            return None
        return _TOP.get(head, "A" if head == "task_context" else "L" if head == "evidence" else None)
    if head == "task_context":
        if tail in _S_TASK:
            return "S"
        if tail in _L_TASK:
            return "L"
        if tail in _W_TASK:
            return "W"
        if tail in _E_TASK:
            return "E"
        return "A"  # open work, identity and snapshot anchors
    if head == "evidence":
        if tail in _S_EVIDENCE:
            return "S"
        if any(marker in tail for marker in _W_EVIDENCE_MARKERS) or _recent_window_name().fullmatch(tail):
            return "W"
        return "L"
    return None


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def members(body) -> dict:
    """``{path: value}`` for every member the table assigns to a block (one level inside the containers)."""
    out = {}
    for key, value in body.items():
        if key in ("task_context", "evidence") and isinstance(value, dict):
            for inner, inner_value in value.items():
                out[f"{key}.{inner}"] = inner_value
        else:
            out[key] = value
    return out


def measure(system_prompt: str, body: dict, *, bytes_per_token: float | None = None) -> dict:
    """Per-block bytes (transmitted JSON form), estimated tokens, member list and sha256.

    ``S`` includes the system prompt. Members outside the five blocks (lookup dialogue,
    packing receipt) are reported under ``protocol``.
    """
    body = deepcopy(body)
    per_block = {name: {} for name in BLOCKS}
    protocol, unassigned = {}, []
    for path, value in members(body).items():
        block = block_of(path)
        text = _encode(value)
        if block is None:
            if path.partition(".")[0] in PROTOCOL:
                protocol[path] = len(text)
            else:
                unassigned.append(path)
            continue
        per_block[block][path] = text
    system_bytes = len((system_prompt or "").encode())
    out = {"schema": "trex.context-blocks.v1", "blocks": {}}
    for name in BLOCKS:
        texts = per_block[name]
        size = sum(len(t) for t in texts.values()) + (system_bytes if name == "S" else 0)
        digest = hashlib.sha256()
        if name == "S":
            digest.update((system_prompt or "").encode())
        for path in sorted(texts):
            digest.update(path.encode() + b"\0" + texts[path].encode() + b"\0")
        entry = {"bytes": size, "members": sorted(texts), "sha256": digest.hexdigest()}
        if bytes_per_token:
            entry["est_tokens"] = int(size / bytes_per_token)
        out["blocks"][name] = entry
    out["dynamic_bytes"] = sum(out["blocks"][b]["bytes"] for b in DYNAMIC)
    out["system_bytes"] = system_bytes
    out["protocol_bytes"] = sum(protocol.values())
    if unassigned:
        out["unassigned"] = sorted(unassigned)
    return out


def model_kind(requested_model: str) -> str:
    return "qwen" if "qwen" in str(requested_model).lower() else "claude"


def preflight(*, requested_model: str, max_output_tokens: int, window_tokens: int | None = None,
              total_kb: float | None = None) -> dict:
    """Do the S target and the dynamic target fit the model's input window?

    Tokens = bytes / measured bytes per token; the limit is 0.9 x (window - output reservation -
    margin). ``core_fits`` is required at prepare; a full lookup round on top of the core is
    allowed to exceed it (``lookup_repack_expected``): the dialogue then re-packs once.
    """
    from .context_limits import context_limits
    kind = model_kind(requested_model)
    window = window_tokens or DEFAULT_WINDOW_TOKENS[kind]
    limit = int(PREFLIGHT_FRACTION * (window - max_output_tokens - SAFETY_MARGIN_TOKENS))
    core = max(b["S"] for b in BUDGETS.values()) + int((total_kb or DEFAULT_TOTAL_KB) * 1000)
    hard = context_limits("structural_campaign")
    lookup = core + hard["lookup_reserve_bytes"] + hard["refusal_reserve_bytes"]
    bpt = BYTES_PER_TOKEN[kind]
    return {"schema": "trex.context-preflight.v1", "model_kind": kind, "window_tokens": window,
            "window_source": "campaign" if window_tokens else "default", "max_output_tokens": max_output_tokens,
            "bytes_per_token": bpt, "limit_tokens": limit, "core_bytes": core, "core_tokens": int(core / bpt),
            "core_fits": core / bpt <= limit, "with_full_lookup_tokens": int(lookup / bpt),
            "lookup_repack_expected": lookup / bpt > limit}


def summary(measured: dict) -> dict:
    """The per-call record form of ``measure``: bytes and sha256 per block."""
    return {name: {"bytes": entry["bytes"], "sha256": entry["sha256"]} for name, entry in measured["blocks"].items()}


__all__ = ["BLOCKS", "BLOCK_STEPS", "BUDGETS", "BYTES_PER_TOKEN", "CAPS", "DEFAULT_TOTAL_KB", "DEFAULT_WINDOW_TOKENS",
           "DYNAMIC", "LOOKUP_REQUEST_KEYS", "PROTOCOL", "SAFETY_MARGIN_TOKENS", "block_of", "budgets", "measure",
           "members", "model_kind", "preflight", "summary"]
