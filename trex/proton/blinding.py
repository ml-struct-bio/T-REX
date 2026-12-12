"""Prospective tau: blinding of lambda>0 L results.

Tau is frozen *prospectively*: the original/lambda0 calibration panel
decides it and the manifest is bound *before* any lambda>0 L result is viewed.
The controller drains a paired block's eight arms in one tranche, so lambda>0
L results always exist before the panel is complete. They are
therefore evaluated and stored but **withheld** from every controlled view
until a tau freeze manifest is bound in the campaign ledger:

* LLM prompts and evidence views (snapshot rows, input rows, EvidenceSummary
  inputs, advisory observations of a lambda>0 arm), paired evidence (L metrics,
  child geometry, retention, matched-lambda0 L contrast, expansion), tau
  calibration inputs see that results exist and
  whether they completed, never their values;
* native Potts scores, sequences and token states of lambda>0 arms are design
  outputs, not L results, and stay visible.

Ledger authority (``state["ph_tau_blinding"]`` of ``sequence_tranches.json``):
the policy is recorded once at controller start (``ph_tau_blinding_policy``),
blinded completions are recorded as they appear (``ph_tau_blinded_results``,
counts and obligation IDs only), and the only unblinding events are the tau
freeze (``ph_tau_freeze``, bound to the freeze manifest SHA256 in the same
transaction) and an explicit operator forfeit (``ph_tau_unblind_forfeit``) that
makes any later tau retrospective. The temporal status of a freeze is derived
from these ledger facts, never from the manifest's own claim.

Storage (ledger storage version 2): the section is part of the compact
canonical state; the event names above are rows of the append-only
``sequence_tranches.events.jsonl`` (``tranches.committed_events``), not an
in-state list. The event-history cross-check is evaluated once, inside the
freeze transaction, over the committed append-only log and recorded in the freeze record
(``event_exposures_at_freeze``); later status reads derive the temporal status
from that ledger record without re-parsing the log.

Default: blinding and the calibration panel are each
off unless the campaign config enables them (``proton.prospective_tau_blinding:
true``, ``proton.tau_calibration.enabled: true``). The policy is frozen on
resume using the same explicit policy. Retrospective tau stays disabled for expansion
unless ``proton.allow_retrospective_tau``.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..identity import digest

SECTION = "ph_tau_blinding"
SECTION_SCHEMA = "trex.ph-tau-blinding.v1"
POLICY_SCHEMA = "trex.ph-tau-blinding-policy.v1"
CONFIG_KEY = "prospective_tau_blinding"
CALIBRATION_CONFIG_KEY = "tau_calibration"
DEFAULTS = "off_unless_enabled_D-B2"  # recorded in every policy derived under these defaults
CALIBRATION_KIND = "ph_calibration_L"  # trex.proton.tau_calibration observation records
UNBLIND_FREEZE = "tau_freeze_manifest"
UNBLIND_FORFEIT = "operator_forfeit_prospective_tau"
L_PREFIX, OBSERVATION_PREFIX = "tranche_L_", "tranche_obs_"
MEANING = ("lambda>0 canonical L results of paired blocks are evaluated and stored but withheld until the "
           "operator binds a tau freeze manifest (prospective tau). Only counts and completion are "
           "shown; L values, retention, L-based Pareto/expansion and export rows are not. tau is chosen by the user "
           "from the controller-written calibration receipt, never by the LLM or by a formula.")


class TauFreezeRefused(ValueError):
    """The operator freeze cannot be prospective (or is otherwise not allowed now)."""


# ---------------------------------------------------------------------------
# Policy (config -> frozen ledger record)
# ---------------------------------------------------------------------------

def policy(config: dict, observation_profile: str) -> dict:
    """The blinding/calibration policy implied by the frozen controller config.

    ``proton.prospective_tau_blinding`` (bool) and
    ``proton.tau_calibration.enabled`` (bool) each default to off; only the
    campaign config enables them. ``proton.tau_calibration.lambda0_solver_seeds``
    is a non-empty subset of the frozen solver seeds (default all).
    """
    from .contracts import SOLVER_SEEDS
    from .calibration import EVALUATOR_SEEDS
    proton = config.get("proton") or {}
    value = proton.get(CONFIG_KEY)
    if value is None:
        enabled, source = False, "default_off"
    elif type(value) is bool:
        enabled, source = value, "config"
    else:
        raise ValueError(f"proton.{CONFIG_KEY} must be a boolean")
    calibration = proton.get(CALIBRATION_CONFIG_KEY) or {}
    if not isinstance(calibration, dict) or set(calibration) - {"enabled", "lambda0_solver_seeds"}:
        raise ValueError(f"proton.{CALIBRATION_CONFIG_KEY} accepts only enabled and lambda0_solver_seeds")
    cal_enabled = calibration.get("enabled", False)  # independent default
    if type(cal_enabled) is not bool:
        raise ValueError(f"proton.{CALIBRATION_CONFIG_KEY}.enabled must be a boolean")
    seeds = calibration.get("lambda0_solver_seeds", list(SOLVER_SEEDS))
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s not in SOLVER_SEEDS for s in seeds)):
        raise ValueError(f"proton.{CALIBRATION_CONFIG_KEY}.lambda0_solver_seeds must be a non-empty subset of "
                         f"{list(SOLVER_SEEDS)}")
    panel = {"enabled": cal_enabled, "stage": "A", "members": ["original_parent", "matched_lambda0"],
             "lambda0_solver_seeds": sorted(seeds), "evaluator_seeds": list(EVALUATOR_SEEDS),
             "canonical_seed": 0, "dispatched_seeds": [s for s in EVALUATOR_SEEDS if s != 0],
             "trigger": "the member's seed-0 canonical L obligation is complete",
             "cost_lane": "ph", "priority": "af2_refold",
             "role": "advisory sigma_eval / Delta_redesign repeats; never strict/SU, never replaces seed 0"}
    from ..backends.af2 import CANDIDATE_HASH_SEED_RULE, canonical_seed_rule
    if canonical_seed_rule(observation_profile) == CANDIDATE_HASH_SEED_RULE:
        # The canonical L uses its per-candidate hash seed; the repeats keep their explicit seeds.
        panel.update(canonical_seed=CANDIDATE_HASH_SEED_RULE,
                     trigger="the member's canonical L obligation is complete",
                     role="advisory sigma_eval / Delta_redesign repeats; never strict/SU, never replaces the canonical L")
    return {"schema": POLICY_SCHEMA, "enabled": enabled, "source": source,
            "defaults": DEFAULTS,
            "observation_profile": observation_profile,
            "calibration_panel": panel}


def _arms(batch):
    """Frozen arm key -> arm of a paired batch (empty for malformed/other batches)."""
    from .contracts import arm_key, paired_arms
    if batch.get("admission_mode") != "paired_block":
        return {}
    try:
        group = batch["paired_group_id"]
        return {arm_key(group, arm): arm for arm in paired_arms()}
    except (KeyError, TypeError, ValueError):
        return {}


def paired_rows(state):
    """(batch, row, arm) for every paired final row bound to a frozen arm key (ledger only)."""
    for batch in state.get("batches", {}).values():
        arms = _arms(batch)
        for row in batch.get("final_rows", []) if arms else []:
            arm = arms.get(row.get("design_key"))
            if arm is not None:
                yield batch, row, arm


def lambda_positive_L_complete(state) -> list[dict]:
    """lambda>0 paired arms whose canonical L obligation is complete now (ledger facts only)."""
    obligations = state.get("obligations", {})
    seen = [{"design_key": row["design_key"], "obligation_id": row["obligation_id"],
             "comparison_group_id": batch.get("paired_group_id")}
            for batch, row, arm in paired_rows(state)
            if arm["lambda"] > 0 and row.get("obligation_id")
            and (obligations.get(row["obligation_id"]) or {}).get("status") == "complete"]
    return sorted(seen, key=lambda x: (x["design_key"], x["obligation_id"]))


STUB_SOURCE = "not_recorded_before_freeze"


def semantic_policy(value: dict | None) -> dict | None:
    """The fields that decide behaviour (prose fields may be reworded without blocking a resume)."""
    if not value:
        return None
    panel = value.get("calibration_panel") or {}
    return {"enabled": value.get("enabled"), "observation_profile": value.get("observation_profile"),
            "calibration_panel": {k: panel.get(k) for k in ("enabled", "stage", "members", "lambda0_solver_seeds",
                                                             "evaluator_seeds", "dispatched_seeds")}}


def _pre_policy_exposures(state) -> list[dict]:
    """lambda>0 L results and observations of lambda>0 arms complete before the policy (visible)."""
    out = lambda_positive_L_complete(state)
    obligations = state.get("obligations", {})
    sources, receipts = set(), set()
    for _, row, arm in paired_rows(state):
        if arm["lambda"] > 0:
            sources.add(digest(row["source_ref"]))
            receipt = (obligations.get(row.get("obligation_id")) or {}).get("receipt_ref")
            if receipt:
                receipts.add(digest(receipt))
    for oid, record in sorted((state.get("advisory_observations") or {}).items()):
        if (record.get("kind") != CALIBRATION_KIND and record.get("status") == "complete"
                and digest(record.get("input_ref")) in sources | receipts):
            out.append({"design_key": None, "observation_id": oid, "reason_detail": "advisory_observation"})
    return out


def configure(ledger, config: dict, observation_profile: str) -> dict:
    """Record the frozen policy once (controller start); later starts must match it.

    lambda>0 results already complete when the policy is first recorded (a
    campaign configured after those completions) were visible, so a
    prospective tau is impossible for that archive; they are recorded as such.
    A section created by a freeze made before any policy was recorded keeps its
    (inactive) stub and records the requested policy separately.
    """
    value = policy(config, observation_profile)

    def apply(state):
        current_section = section(state)
        if current_section is not None:
            recorded = current_section.get("policy") or {}
            if recorded.get("source") == STUB_SOURCE:
                current_section["policy_requested_after_freeze"] = value
                return current_section
            if semantic_policy(recorded) != semantic_policy(value):
                raise ValueError("Cannot change the frozen prospective-tau blinding policy on resume")
            return current_section
        state[SECTION] = {"schema": SECTION_SCHEMA, "policy": value,
                          "configured_at_revision": state["revision"] + 1,
                          "exposed_before_policy": _pre_policy_exposures(state),
                          # Blocks reserved before the policy carry no calibration commitment
                          # (tau_calibration.ph_calibration_pending); their repeats are best effort.
                          "pre_policy_batches": sorted(bid for bid, b in state.get("batches", {}).items()
                                                       if b.get("admission_mode") == "paired_block"),
                          "blinded_results": {}, "calibration_receipts": [], "freeze": None, "unblinded": None}
        return state[SECTION]
    return ledger._mutate("ph_tau_blinding_policy", {"policy_sha256": digest(value)}, apply)


def section(state) -> dict | None:
    value = state.get(SECTION)
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("schema") != SECTION_SCHEMA:
        raise ValueError("Unsupported saved tau-blinding section")
    recorded = value.get("policy")
    if not isinstance(recorded, dict) or recorded.get("schema") != POLICY_SCHEMA:
        raise ValueError("Unsupported saved tau-blinding policy")
    if recorded.get("source") != STUB_SOURCE and recorded.get("defaults") != DEFAULTS:
        raise ValueError("Unsupported saved tau-blinding defaults; no implicit policy migration")
    return value


# ---------------------------------------------------------------------------
# What is withheld now (ledger only; cheap; used by every view)
# ---------------------------------------------------------------------------

def status_of(state) -> str:
    current = section(state)
    if current is None:
        return "not_configured"
    if not current["policy"]["enabled"]:
        return "disabled_by_policy"
    unblinded = current.get("unblinded")
    if unblinded is not None:
        return "unblinded_by_tau_freeze" if unblinded.get("basis") == UNBLIND_FREEZE else "unblinded_by_operator_forfeit"
    if current.get("exposed_before_policy"):
        return "inactive_lambda_positive_L_visible_before_policy"
    return "blinded_pending_tau_freeze"


def view(state) -> dict:
    """Blinded obligation/observation IDs and per-group counts (no values)."""
    status = status_of(state)
    active = status == "blinded_pending_tau_freeze"
    obligations = state.get("obligations", {})
    # An obligation is visible when a non-lambda>0 row carries it (a lambda0 arm or a core row
    # that created it). A core batch that merely *references* a claimed lambda>0 obligation
    # (shared/alternate pose of the same molecule) never unblinds it.
    positive, other, sources, groups = {}, set(), set(), {}
    for batch in state.get("batches", {}).values():
        arms = _arms(batch)
        for row in batch.get("final_rows", []):
            arm = arms.get(row.get("design_key"))
            oid = row.get("obligation_id")
            if arm is not None and arm["lambda"] > 0:
                group = groups.setdefault(batch["paired_group_id"], {
                    "comparison_group_id": batch["paired_group_id"],
                    "lambda_positive_arms": sum(a["lambda"] > 0 for a in arms.values()),
                    "offered": 0, "L_complete": 0, "L_pending": 0, "canonical_evaluation_incomplete": 0, "not_evaluated": 0})
                group["offered"] += 1
                status_ = (obligations.get(oid) or {}).get("status") if oid else None
                key = ("L_complete" if status_ == "complete" else "canonical_evaluation_incomplete" if status_ == "incomplete"
                       else "L_pending" if status_ else "not_evaluated")
                group[key] += 1
                sources.add(digest(row["source_ref"]))
                if oid:
                    positive.setdefault(oid, []).append(row["design_key"])
            elif oid:
                other.add(oid)
    blinded = (set(positive) - other) if active else set()
    receipts = {digest(obligations[oid]["receipt_ref"]) for oid in blinded
                if (obligations.get(oid) or {}).get("receipt_ref")}
    molecules = {obligations[oid].get("molecule_key") for oid in blinded if oid in obligations}
    observations = set()
    if active:
        for oid, record in (state.get("advisory_observations") or {}).items():
            if record.get("kind") == CALIBRATION_KIND:
                continue
            if digest(record.get("input_ref")) in sources | receipts or record.get("molecule_key") in molecules:
                observations.add(oid)
    totals = {k: sum(g[k] for g in groups.values()) for k in ("offered", "L_complete", "L_pending",
                                                               "canonical_evaluation_incomplete", "not_evaluated")}
    return {"status": status, "active": active, "obligations": blinded, "observations": observations,
            "groups": groups, "totals": totals}


def _attempt_subject(parent_id: str, prefix: str) -> str | None:
    if not isinstance(parent_id, str) or not parent_id.startswith(prefix):
        return None
    return parent_id[len(prefix):].rsplit("_a", 1)[0]


def withheld(current: dict, record) -> bool:
    """True for an archive row that carries a blinded lambda>0 L result (any attempt)."""
    if not current["active"]:
        return False
    bins = getattr(record, "bins", None) or {}
    if bins.get("tranche_obligation_id") in current["obligations"]:
        return True
    if bins.get("observation_id") in current["observations"]:
        return True
    for parent in getattr(record, "parent_ids", None) or []:
        if (_attempt_subject(parent, L_PREFIX) in current["obligations"]
                or _attempt_subject(parent, OBSERVATION_PREFIX) in current["observations"]):
            return True
    return False


def read_state(archive_root) -> dict | None:
    """Read-only ledger state (no lock file is created; the committed snapshot + journal are read
    lock-free and folded)."""
    path = Path(archive_root) / "sequence_tranches.json"
    if not path.is_file():
        return None
    from ..execution.ledger_store import read_folded
    return read_folded(path)[0]


def visible_results(archive, results, *, state=None):
    """``results`` without blinded lambda>0 L rows (identity when nothing is blinded)."""
    state = state if state is not None else read_state(getattr(archive, "root", archive))
    if state is None:
        return list(results)
    current = view(state)
    if not current["active"]:
        return list(results)
    return [r for r in results if not withheld(current, r)]


def visible_observation_state(state, current=None) -> dict:
    """Ledger state copy without blinded advisory observation records (for context rows)."""
    current = current or view(state)
    if not current["observations"]:
        return state
    records = {k: v for k, v in (state.get("advisory_observations") or {}).items()
               if k not in current["observations"]}
    return {**state, "advisory_observations": records}


def redacted_state(state, current=None) -> dict:
    """Ledger copy whose blinded obligations keep their status but no receipt ref/evaluation key."""
    current = current or view(state)
    if not current["obligations"]:
        return state
    obligations = dict(state.get("obligations", {}))
    for oid in current["obligations"]:
        if oid in obligations:
            obligations[oid] = {**obligations[oid], "receipt_ref": None, "evaluation_key": None,
                                "L_values_withheld": True}
    return {**state, "obligations": obligations}


def record_blinded(ledger) -> dict | None:
    """Record newly complete blinded lambda>0 L obligations (IDs and counts, never values)."""
    state = ledger.read()
    current = view(state)
    if not current["active"]:
        return None
    obligations = state.get("obligations", {})
    complete = sorted(oid for oid in current["obligations"]
                      if (obligations.get(oid) or {}).get("status") == "complete")
    known = set((section(state) or {}).get("blinded_results", {}))
    new = [oid for oid in complete if oid not in known]
    if not new:
        return None

    def apply(state):
        target = state[SECTION].setdefault("blinded_results", {})
        if state[SECTION].get("unblinded") is not None:
            return []  # unblinded in between: nothing more is blinded
        added = []
        for oid in new:
            if oid not in target and (state["obligations"].get(oid) or {}).get("status") == "complete":
                target[oid] = {"blinded_at_revision": state["revision"] + 1, "status": "complete_blinded"}
                added.append(oid)
        return added
    added = ledger._mutate("ph_tau_blinded_results", {"obligation_ids": new}, apply)
    return {"recorded": added, "blinded_complete_total": len(known) + len(added)}


# ---------------------------------------------------------------------------
# Freeze binding, temporal status and unblinding
# ---------------------------------------------------------------------------

def exposures(state) -> list[dict]:
    """Reasons a tau frozen now would be retrospective (ledger facts only)."""
    current = section(state)
    if current is None or not current["policy"]["enabled"]:
        return [{"reason": "lambda_positive_L_complete_without_blinding", **x}
                for x in lambda_positive_L_complete(state)]
    out = [{"reason": "lambda_positive_result_complete_before_blinding_policy", **x}
           for x in current.get("exposed_before_policy", [])]
    unblinded = current.get("unblinded")
    if unblinded is not None:
        out.append({"reason": f"unblinded:{unblinded.get('basis')}", "at_revision": unblinded.get("at_revision")})
    return out


def _event_exposures(state, freeze_revision, events) -> list[dict]:
    """Cross-check the explicit committed append-only event history."""
    if not isinstance(events, list):
        raise ValueError("Committed tranche event history is required for a tau freeze")
    out = []
    current = section(state) or {}
    positive = {row["obligation_id"] for _, row, arm in paired_rows(state)
                if arm["lambda"] > 0 and row.get("obligation_id")}
    policy_revision = current.get("configured_at_revision")
    blinded = bool((current.get("policy") or {}).get("enabled"))
    for event in events:
        revision = event.get("revision")
        if not isinstance(revision, int) or revision >= freeze_revision:
            continue
        name, payload = event.get("event"), event.get("payload") or {}
        if name in {"ph_tau_unblind_forfeit", "ph_tau_freeze"}:
            out.append({"reason": f"event:{name}", "revision": revision})
        elif (name == "finish_evaluation" and payload.get("receipt_ref")
              and payload.get("obligation_id") in positive
              and (not blinded or policy_revision is None or revision < policy_revision)):
            out.append({"reason": "event:lambda_positive_L_complete_while_visible", "revision": revision,
                        "obligation_id": payload.get("obligation_id")})
    return out


def freeze_binding(state, manifest_sha256: str) -> dict:
    """The ledger's record of this freeze manifest and its derived temporal status.

    Raises ``LookupError`` when the manifest is not bound in this ledger.
    """
    current = section(state)
    freeze = (current or {}).get("freeze")
    if not freeze or freeze.get("manifest_sha256") != manifest_sha256:
        raise LookupError("Freeze manifest is not bound in the campaign ledger")
    revision = freeze["bound_at_revision"]
    recorded = freeze.get("exposures_at_freeze") or []
    # The freeze transaction already checked and recorded the committed event log.
    if not isinstance(freeze.get("event_exposures_at_freeze"), list):
        raise ValueError("Unsupported tau freeze without its recorded event-history check")
    events = list(freeze["event_exposures_at_freeze"])
    unblinded = current.get("unblinded") or {}
    blinded = bool(current["policy"]["enabled"])
    consistent_unblind = (not blinded or (unblinded.get("basis") == UNBLIND_FREEZE
                                          and unblinded.get("manifest_sha256") == manifest_sha256
                                          and unblinded.get("at_revision") == revision))
    prospective = not recorded and not events and consistent_unblind
    return {"temporal_status": "prospective" if prospective else "retrospective",
            "derived_from": "campaign ledger (ph_tau_blinding section and event history)",
            "bound_at_revision": revision, "blinding_policy_enabled": blinded,
            "exposures_at_freeze": recorded, "event_exposures": events,
            "unblind_bound_to_manifest": consistent_unblind}


def bind_freeze(state, *, manifest: dict, manifest_sha256: str, allow_retrospective: bool,
                events=None) -> dict:
    """Inside the freeze ledger transaction: bind the manifest and unblind (one event).

    ``events`` is the committed event history at the freeze (``tranches.committed_events``);
    an exposure it shows makes the freeze retrospective exactly like a section exposure."""
    current = section(state)
    if current is None:
        # A freeze before policy configuration records that blinding was not active.
        current = state[SECTION] = {"schema": SECTION_SCHEMA,
                                    "policy": {"schema": POLICY_SCHEMA, "enabled": False, "source": STUB_SOURCE},
                                    "configured_at_revision": None, "exposed_before_policy": [],
                                    "blinded_results": {}, "calibration_receipts": [], "freeze": None,
                                    "unblinded": None}
    if current.get("freeze") is not None:
        raise TauFreezeRefused("tau is already frozen for this campaign; a new value needs a new cohort")
    revision = state["revision"] + 1
    event_found = _event_exposures(state, revision, events)
    found = exposures(state)
    if (found or event_found) and not allow_retrospective:
        first = (found or event_found)[0]
        raise TauFreezeRefused("A prospective tau is no longer possible: lambda>0 L results were visible "
                               f"({first['reason']}); refusing to freeze")
    current["freeze"] = {"manifest_sha256": manifest_sha256, "manifest_id": manifest["manifest_id"],
                         "calibration_receipt_id": manifest["calibration_receipt_id"],
                         "calibration_receipt_sha256": manifest["calibration_receipt_sha256"],
                         "calibration_receipt_source": manifest.get("calibration_receipt_source"),
                         "tau": dict(manifest["tau"]), "reviewer": manifest["reviewer"],
                         "temporal_status": "retrospective" if found or event_found else "prospective",
                         "exposures_at_freeze": found, "event_exposures_at_freeze": event_found,
                         "bound_at_revision": revision,
                         "blinded_lambda_positive_L_complete": len(current.get("blinded_results", {}))}
    if current["policy"]["enabled"] and current.get("unblinded") is None:
        current["unblinded"] = {"basis": UNBLIND_FREEZE, "manifest_sha256": manifest_sha256,
                                "at_revision": revision}
    return current["freeze"]


def forfeit(ledger, *, reason: str, operator: str) -> dict:
    """Operator unblinding without a freeze (e.g. at the deadline): any later tau is retrospective."""
    if not isinstance(reason, str) or len(reason.strip()) < 10 or not isinstance(operator, str) or not operator:
        raise ValueError("Forfeit needs an operator and a written reason")

    def apply(state):
        current = section(state)
        if current is None or not current["policy"]["enabled"]:
            raise TauFreezeRefused("Blinding is not active for this campaign")
        if current.get("unblinded") is not None:
            return current["unblinded"]
        current["unblinded"] = {"basis": UNBLIND_FORFEIT, "reason": reason, "operator": operator,
                                "at_revision": state["revision"] + 1,
                                "consequence": "prospective tau impossible; any later tau is retrospective"}
        return current["unblinded"]
    return ledger._mutate("ph_tau_unblind_forfeit", {"reason": reason, "operator": operator}, apply)


def record_calibration_receipt(ledger, entry: dict) -> list[dict]:
    """Append a controller-written calibration receipt to the ledger section (idempotent)."""
    def apply(state):
        current = section(state)
        if current is None:
            raise ValueError("tau blinding/calibration policy not configured")
        receipts = current.setdefault("calibration_receipts", [])
        if any(r["receipt_id"] == entry["receipt_id"] for r in receipts):
            return receipts
        receipts.append({**entry, "recorded_at_revision": state["revision"] + 1})
        return receipts
    return ledger._mutate("ph_tau_calibration_receipt", {"receipt_id": entry["receipt_id"],
                                                         "sha256": entry["sha256"]}, apply)


# ---------------------------------------------------------------------------
# Compact view for the evidence context (both LLM roles) and the operator
# ---------------------------------------------------------------------------

def context_view(state, *, calibration: dict | None = None, tau: dict | None = None) -> dict:
    current = view(state)
    record = section(state) or {}
    receipts = record.get("calibration_receipts", [])
    freeze = record.get("freeze")
    return {"schema": "trex.ph-tau-context.v1", "blinding_status": current["status"],
            "policy_source": (record.get("policy") or {}).get("source"),
            "lambda_positive_results": {"groups": sorted(current["groups"].values(),
                                                         key=lambda g: g["comparison_group_id"]),
                                        "totals": current["totals"],
                                        "values_withheld": current["active"]},
            "calibration": calibration,
            "latest_calibration_receipt": None if not receipts else {
                k: receipts[-1].get(k) for k in ("receipt_id", "sha256", "path", "complete_members",
                                                 "seed_variability_informative", "recorded_at_revision")},
            "freeze": None if not freeze else {k: freeze.get(k) for k in ("temporal_status", "bound_at_revision",
                                                                         "manifest_sha256", "tau")},
            "tau_status": None if tau is None else {k: tau.get(k) for k in ("status", "temporal_status",
                                                                           "expansion_enabled", "failure")},
            "operator_action": ("tau freeze is an operator decision (trex campaign tau-freeze) from the "
                                "latest calibration receipt; the LLM cannot set or request a tau value"),
            # The withholding text only while values are withheld (as the paired-group
            # view does); with blinding disabled or lifted, lambda>0 values are shown.
            **({"meaning": MEANING} if current["active"] else {})}


def planning_signature(state) -> tuple:
    """Planning signature part: a blinding/calibration change ends a zero-approval backoff."""
    current = section(state) or {}
    return (status_of(state), len(current.get("blinded_results") or {}),
            len(current.get("calibration_receipts") or []), (current.get("freeze") or {}).get("manifest_sha256"))


def unblind_condition() -> str:
    return "operator binds a tau freeze manifest: trex campaign tau-freeze (or scripts/qualify_proton_tau.py freeze)"


__all__ = ["CALIBRATION_KIND", "MEANING", "SECTION", "TauFreezeRefused", "bind_freeze", "configure",
           "redacted_state", "semantic_policy",
           "context_view", "exposures", "forfeit", "freeze_binding", "lambda_positive_L_complete", "paired_rows",
           "planning_signature",
           "policy", "read_state", "record_blinded", "record_calibration_receipt", "status_of", "view",
           "visible_observation_state", "visible_results", "withheld"]
