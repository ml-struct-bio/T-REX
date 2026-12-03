"""Controller-dispatched tau calibration panel.

The panel is fixed by the frozen policy recorded in the ledger before any
lambda>0 result can be viewed (``trex.proton.blinding.policy``): for every
Stage A paired block, its original parent and its matched lambda0 arms (the
configured solver seeds). Each member's canonical L is evaluator seed 0; this
module dispatches the *same* frozen input/reference at evaluator seeds 1 and 2
as advisory observations:

* exact request keys per seed (``observations.identity``), stored in the advisory
  observation records of the tranche ledger (same lock, ceiling, claim/finish,
  failure-class retry and restart outbox), never a canonical obligation, never
  strict/SU, never a replacement of seed 0;
* one accounting path: a Stage A block's repeats are a
  pH-lane commitment from the moment the block is reserved
  (``ph_calibration_pending``, counted by ``tranches._reserved``,
  ``tranches._ph_usage`` and ``tranches._ph_commitment``); each repeat is then
  admitted through ``observations.ledger.add(..., cost_lane="ph")``
  (the reservation moves from pending to the record; the transition is never a
  new commitment), charged once by the observation finish path
  (``spent_gpu_h`` and the pH allocation, overrun recorded per lease) and
  never also through ``TrancheLedger.charge_ph_auxiliary`` (out-of-band
  calibration only); dispatched at canonical-L priority
  (``tranche_controller.dispatch_order``);
* dispatched once the member's seed-0 L is complete (no seed is spent on an
  input whose canonical L failed); drained after a campaign stop like the
  committed L of the block it calibrates.

When no panel work is in flight, the receipt (``calibration.calibration_receipt``:
sigma_eval mean/SD ddof=1/all values per member; Delta_redesign parent vs
lambda0 on the same seeds with the seed-0 parent-relative delta;
``seed_variability_informative``) is written automatically, recorded in the
ledger and printed for the operator. No tau is computed: tau is the user's
choice (``trex campaign tau-freeze``). lambda>0 arms are never panel members.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..identity import RecordRef, atomic_json, digest
from . import blinding

KIND = blinding.CALIBRATION_KIND
PROTOCOL_ID = "ph_tau_sigma_eval_seed_panel_v1"
SPEC = {"protocol_id": PROTOCOL_ID, "kind": KIND, "evaluator_seeds": [0, 1, 2], "canonical_seed": 0,
        "dispatched_seeds": [1, 2], "input": "member's frozen canonical L input and metric reference, unchanged",
        "evaluator": "campaign canonical AF2 profile (af2_refold), only the evaluator seed differs",
        "role": "advisory sigma_eval/Delta_redesign repeat; never strict/SU; never replaces seed 0",
        "plan": "fixed evaluator-seed panel on frozen canonical inputs"}
SPEC_SHA256 = digest(SPEC)
RECEIPTS_DIR = ("proton_registry", "tau", "calibration_receipts")
ACTIVE = frozenset({"queued", "running", "held"})


def _per_repeat_gpu_h(state) -> float:
    from ..execution.tranches import MAX_ATTEMPTS
    return state["L_cap_gpu_h"] * MAX_ATTEMPTS


def _calibration_active(state):
    """The panel rule when calibration still has to run (enabled, pH limits, no freeze)."""
    current = blinding.section(state)
    rule = _rule(state)
    if (not current or not rule or not rule.get("enabled") or current.get("freeze") is not None
            or not state.get("ph_limits")):
        return None
    return rule


def ph_calibration_pending(state) -> float:
    """GPU-h of panel repeats committed by reserved Stage A blocks but not yet admitted.

    The repeats of a block are a commitment from the moment the block is
    reserved (calibration is part of the required pH reservation), so a
    later block cannot consume the budget its calibration needs. Ledger only; blocks
    reserved before the policy was recorded carry no commitment. Monotone
    non-increasing until the next reservation: a member's pending repeats become
    admitted records (same amount) or vanish (seed-0 L incomplete, block sealed
    without the arm, tau frozen).
    """
    rule = _calibration_active(state)
    if rule is None:
        return 0.
    from .contracts import arm_key
    per = _per_repeat_gpu_h(state)
    seeds = rule["dispatched_seeds"]
    exempt = set((blinding.section(state) or {}).get("pre_policy_batches", []))
    existing = _by_member(state)
    obligations = state.get("obligations", {})
    parents = _parent_obligations(state)
    counted, parent_seen, pending = set(), set(), 0.

    def missing(oid):
        if oid is None or oid in counted or (obligations.get(oid) or {}).get("status") == "incomplete":
            return 0.
        counted.add(oid)
        have = existing.get(oid, {})
        return sum(s not in have for s in seeds) * per

    from ..execution.tranches import never_started
    for bid, batch in state.get("batches", {}).items():
        contract = batch.get("paired_contract") or {}
        if (bid in exempt or batch.get("admission_mode") != "paired_block"
                or contract.get("stage", "A") != rule["stage"] or never_started(batch)):
            continue  # A released never-started block commits no calibration
        origin = contract.get("origin_parent_key")
        if origin not in parent_seen:
            parent_seen.add(origin)
            parent_oid = parents.get(origin)
            # A parent without a canonical L obligation in this ledger (an imported root) is
            # not a panel member (``members`` lists it unresolved and nothing is dispatched for it),
            # so it commits no pending repeats that could never be admitted or vanish.
            pending += missing(parent_oid) if parent_oid else 0.
        rows = {row.get("design_key"): row for row in batch.get("final_rows", [])}
        for solver_seed in rule["lambda0_solver_seeds"]:
            row = rows.get(arm_key(batch["paired_group_id"], {"lambda": 0.0, "solver_seed": solver_seed}))
            if row is None:
                pending += 0. if batch.get("batch_sealed") else len(seeds) * per
            else:
                pending += missing(row.get("obligation_id"))
    return pending


def block_calibration_gpu_h(state, contract) -> float:
    """Calibration commitment a new paired block adds (for the reservation preflight)."""
    rule = _calibration_active(state)
    if rule is None or (contract or {}).get("stage", "A") != rule["stage"]:
        return 0.
    per = _per_repeat_gpu_h(state)
    exempt = set((blinding.section(state) or {}).get("pre_policy_batches", []))
    from ..execution.tranches import never_started
    parent_known = any((b.get("paired_contract") or {}).get("origin_parent_key") == contract.get("origin_parent_key")
                       and bid not in exempt and not never_started(b) for bid, b in state.get("batches", {}).items()
                       if b.get("admission_mode") == "paired_block")
    repeats = len(rule["lambda0_solver_seeds"]) * len(rule["dispatched_seeds"])
    return (repeats + (0 if parent_known else len(rule["dispatched_seeds"]))) * per


def panel_commitment_rule(state) -> dict | None:
    """Per-block and per-new-parent repeat commitment for the pilot-level check (None when inactive)."""
    rule = _calibration_active(state)
    if rule is None:
        return None
    per = _per_repeat_gpu_h(state)
    return {"per_block_gpu_h": len(rule["lambda0_solver_seeds"]) * len(rule["dispatched_seeds"]) * per,
            "per_new_parent_gpu_h": len(rule["dispatched_seeds"]) * per,
            "basis": "controller panel rule: evaluator seed repeats x L attempt cap x max attempts"}


def ph_calibration_usage(state) -> dict:
    """Calibration part of the pH-lane usage (reporting/budget helper, not a ledger hook).

    Admitted repeats (``kind == ph_calibration_L`` records: reservation + charges)
    plus repeats committed by reserved blocks but not yet admitted. The ledger
    itself counts admitted repeats as pH observation records
    (``tranches._ph_observations``) and the pending part via
    ``tranches._calibration_pending``; this function only isolates the
    calibration share (e.g. ``budget.pilot_level_budget_receipt`` nets the
    configured fixed calibration estimate against it), so nothing is counted twice.
    The GPU interval of each repeat and its allocated L CPU threads, like a
    canonical L of the lane.
    """
    gpu = 0.
    for record in records(state).values():
        gpu += record.get("reserved_gpu_h", 0.) + sum(a.get("charged_gpu_h", 0.) for a in record.get("attempts", []))
    gpu += ph_calibration_pending(state)
    cpu = gpu * state.get("ph_L_cpu_threads", 0) if state.get("ph_limits") else 0.
    return {"gpu_h": gpu, "cpu_core_h": cpu}


def records(state) -> dict:
    return {oid: r for oid, r in (state.get("advisory_observations") or {}).items() if r.get("kind") == KIND}


def _rule(state):
    current = blinding.section(state)
    return None if current is None else current["policy"].get("calibration_panel")


def _parent_obligations(state) -> dict:
    """origin parent key (digest of the source ref) -> canonical primary L obligation ID."""
    out = {}
    for oid, obligation in sorted(state.get("obligations", {}).items()):
        if obligation.get("canonical_primary", True):
            out.setdefault(digest(obligation["source_ref"]), oid)
    return out


def members(state) -> dict:
    """Pre-specified panel members (ledger only): parents and matched lambda0 arms of Stage A blocks.

    lambda>0 arms are never members (the panel is original/lambda0 only).
    """
    rule = _rule(state)
    if not rule:
        return {"members": [], "unresolved": []}
    parents = _parent_obligations(state)
    out, unresolved = {}, []
    from ..execution.tranches import never_started
    for batch in state.get("batches", {}).values():
        arms = blinding._arms(batch)
        contract = batch.get("paired_contract") or {}
        if not arms or contract.get("stage", "A") != rule["stage"] or never_started(batch):
            continue  # A released never-started block calibrates nothing
        group, origin = batch["paired_group_id"], contract.get("origin_parent_key")
        parent_oid = parents.get(origin) if origin else None
        if parent_oid is None:
            unresolved.append({"comparison_group_id": group, "reason": "parent_canonical_L_obligation_unresolved"})
        else:
            parent = out.setdefault(f"parent:{origin}", {
                "member_id": f"parent:{origin}", "role": "original_parent", "origin_parent_key": origin,
                "obligation_id": parent_oid, "comparison_group_ids": []})
            parent["comparison_group_ids"].append(group)
        for row in batch.get("final_rows", []):
            arm = arms.get(row.get("design_key"))
            if arm is None or arm["lambda"] != 0 or arm["solver_seed"] not in rule["lambda0_solver_seeds"]:
                continue
            if not row.get("obligation_id"):
                unresolved.append({"comparison_group_id": group, "design_key": row["design_key"],
                                   "reason": "lambda0_arm_has_no_canonical_L_obligation"})
                continue
            out[f"lambda0:{row['design_key']}"] = {
                "member_id": f"lambda0:{row['design_key']}", "role": "matched_lambda0", "origin_parent_key": origin,
                "obligation_id": row["obligation_id"], "comparison_group_ids": [group],
                "design_key": row["design_key"], "solver_seed": arm["solver_seed"]}
    return {"members": sorted(out.values(), key=lambda m: m["member_id"]), "unresolved": unresolved}


def _request(adapter, state, obligation, seed):
    from ..execution.tranches import obligation_frozen_input
    from ..observations.identity import pose_view, request_identity, request_key
    # An obligation references its final row; the full frozen input
    # (pose identities, chain map) is resolved and verified from that row.
    frozen = obligation_frozen_input(state, obligation)
    model = _member_model(adapter, state, obligation)
    identity = request_identity(
        kind=KIND, protocol_id=PROTOCOL_ID, protocol_spec_sha256=SPEC_SHA256, molecule_key=obligation["molecule_key"],
        target=adapter.target_profile, input_pose=pose_view(frozen["identity"]),
        metric_reference=pose_view(frozen["reference_identity"]), evaluator=adapter.evaluator, seeds=[seed],
        preparation="af2_refold_input_pdb_wildtype",
        extra={"canonical_seed0_request_key": obligation["request_key"],
               "observation_profile": getattr(adapter, "observation_profile", "canonical_af2_target_aligned"),
               **({"af2_model": model} if model is not None else {})})
    payload = {k: frozen[k] for k in ("path", "file_sha256", "reference_path", "reference_sha256", "pose_sha256",
                                      "identity", "reference_identity", "chain_map")}
    payload.update(target_chains=list(frozen["chain_map"]["target_chains"]),
                   binder_chain=frozen["chain_map"]["binder_chain"],
                   axes_profile=getattr(adapter, "observation_profile", "canonical_af2_target_aligned"),
                   target_profile=adapter.target_profile, evaluator_seed=seed, source_ref=obligation["source_ref"])
    if model is not None:
        # The repeats run the model of the member's canonical L (the parent's L model).
        payload["af2_model"] = model
    return identity, request_key(identity), payload


def _member_model(adapter, state, obligation):
    """Model of the member's canonical L under the drawing rule (``l_model``), else None (model_1)."""
    from ..af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
    l_model = getattr(adapter, "l_model", None)
    if l_model is None or model_rule(getattr(adapter, "observation_profile", None)) != CANDIDATE_HASH_MODEL_RULE:
        return None
    return l_model(obligation["obligation_id"], state)


def _admit_member(adapter, member, seeds):
    """One ledger transaction: both repeats of one member (idempotent by exact key)."""
    from ..execution.tranches import MAX_ATTEMPTS
    from ..observations import ledger as observation_ledger
    prepared = []
    state = adapter.ledger.read()
    obligation = state["obligations"][member["obligation_id"]]
    for seed in seeds:
        prepared.append((seed, *_request(adapter, state, obligation, seed)))

    def apply(state):
        from ..execution.allocation_accounting import validate_authority
        validate_authority(adapter, state)
        if not state.get("ph_limits"):
            raise ValueError("pH limits not configured: calibration is charged to the pH lane")
        # The repeats were committed with their block's reservation, so like
        # admitted L and approved observations they drain despite an unacknowledged
        # lease overrun; the budget invariant (_check_budget) still applies.
        if state["evaluator_health"] != "healthy":
            raise ValueError("Calibration repeats share the canonical evaluator; it is not healthy")
        created = []
        for seed, identity, key, payload in prepared:
            oid, new = observation_ledger.add(
                state, request_key=key, kind=KIND, protocol_id=PROTOCOL_ID, protocol_spec_sha256=SPEC_SHA256,
                molecule_key=obligation["molecule_key"], batch_id=obligation["batch_id"],
                input_ref=obligation["source_ref"], frozen=payload, request_identity=identity,
                execution_family=EXECUTION_FAMILY, attempt_cap_gpu_h=state["L_cap_gpu_h"],
                max_attempts=MAX_ATTEMPTS, barrier_contract="advisory_non_blocking",
                alias=digest({"tau_calibration": key}),
                request={"request_id": f"tau_calibration:{member['member_id']}:seed{seed}",
                         "decision_id": "controller:tau_calibration_panel", "input_ref": obligation["source_ref"]},
                cost_lane="ph")  # Reserved on the pH lane inside this transaction
            if new:
                observation_ledger.records(state)[oid].update(
                    role="ph_tau_calibration_advisory",
                    calibration={"member_id": member["member_id"], "member_role": member["role"],
                                 "seed0_obligation_id": member["obligation_id"], "evaluator_seed": seed,
                                 "comparison_group_ids": list(member["comparison_group_ids"])})
                created.append(oid)
        return created
    return adapter.ledger._mutate("ph_tau_calibration_admit", {"member_id": member["member_id"],
                                                               "seeds": list(seeds)}, apply)


def outstanding(state) -> list[str]:
    """Admitted calibration repeats not yet terminal (queued/running/held)."""
    return sorted(oid for oid, record in records(state).items() if record.get("status") in ACTIVE)


def _by_member(state) -> dict:
    out = {}
    for oid, record in records(state).items():
        info = record.get("calibration") or {}
        out.setdefault(info.get("seed0_obligation_id"), {})[info.get("evaluator_seed")] = (oid, record)
    return out


EXECUTION_FAMILY = "observation_af2"


def adapter_problem() -> str | None:
    """Repeats run through the advisory AF2 observation adapter; never queue work nothing can run."""
    from ..observations.protocols import EXECUTION_ADAPTERS, _adapter_registered
    if _adapter_registered(EXECUTION_FAMILY):
        return None
    return f"execution_adapter_not_registered: TREX_BACKEND_PLUGINS lacks {EXECUTION_ADAPTERS[EXECUTION_FAMILY]}"


def dispatch(adapter) -> dict:
    """Admit the repeats of every member whose seed-0 L is complete (pH budget permitting)."""
    from ..execution.tranches import ReservationRejected
    problem = adapter_problem()
    if problem:
        return {"admitted": [], "blocked": {"reason": problem}}
    state = adapter.ledger.read()
    rule = _rule(state)
    panel = members(state)
    existing = _by_member(state)
    admitted, refused = [], []
    for member in panel["members"]:
        obligation = state["obligations"].get(member["obligation_id"]) or {}
        if obligation.get("status") != "complete":
            continue
        missing = [s for s in rule["dispatched_seeds"] if s not in existing.get(member["obligation_id"], {})]
        if not missing:
            continue
        try:
            admitted.extend(_admit_member(adapter, member, missing))
        except (ReservationRejected, ValueError, KeyError) as exc:
            refused.append({"member_id": member["member_id"], "reason": f"{type(exc).__name__}: {exc}"[:300]})
    _REFUSED[str(adapter.archive.root)] = {r["member_id"]: r["reason"] for r in refused}
    return {"admitted": admitted, "blocked": refused[0] if refused else None, "refused": refused}


_REFUSED: dict = {}  # archive root -> member_id -> reason of the last refused admission (this process)


def _report(row):
    return Path(row.artifacts["af2_report_path"]), row.artifacts["af2_report_sha256"]


def _observations(adapter, state, member, rows):
    """Seed 0 from the canonical L row, seeds 1/2 from the advisory repeats (verified receipts)."""
    from .calibration import load_af2_observation
    obligation = state["obligations"][member["obligation_id"]]
    repeats = _by_member(state).get(member["obligation_id"], {})
    # The member's canonical L ran its own canonical seed (0 under seed zero) and the member's L
    # model; the repeats ran their panel seeds on that model.
    canonical_seed = adapter.canonical_seed(member["obligation_id"]) if hasattr(adapter, "canonical_seed") else 0
    model = _member_model(adapter, state, obligation) or "model_1_multimer_v3"
    sources = [(0, RecordRef(**obligation["receipt_ref"]))]
    for seed in sorted(repeats):
        sources.append((seed, RecordRef(**repeats[seed][1]["receipt"]["result_ref"])))
    from ..schemas import to_jsonable
    out = []
    for seed, ref in sources:
        row = rows.get(ref.local_id)
        if row is None or ref.archive_id != adapter.origin:
            raise ValueError(f"Calibration seed {seed} row is not in this archive")
        if digest(to_jsonable(row)) != ref.row_sha256:
            raise ValueError(f"Calibration seed {seed} row changed")
        path, sha = _report(row)
        value = load_af2_observation(path, sha, molecule_key=obligation["molecule_key"],
                                     evaluator_profile=adapter.evaluator,
                                     target_profile_sha256=digest(adapter.target_profile),
                                     observation_profile=getattr(adapter, "observation_profile", "canonical_af2_target_aligned"),
                                     af2_model=model)
        requested = canonical_seed if seed == 0 else seed
        if value["seed"] != requested:
            raise ValueError(f"Calibration receipt seed {value['seed']} is not the requested seed {requested}")
        out.append(value)
    return out


def assess(adapter, state=None) -> dict:
    """Panel coverage and, when nothing is in flight, the observation sets of complete members."""
    state = state if state is not None else adapter.ledger.read()
    rule = _rule(state)
    if not rule or not rule.get("enabled"):
        return {"status": "disabled_by_policy"}
    panel = members(state)
    repeats = _by_member(state)
    refused = _REFUSED.get(str(getattr(getattr(adapter, "archive", None), "root", "")), {})
    complete, incomplete, in_flight, awaiting = [], [], [], []
    for member in panel["members"]:
        obligation = state["obligations"].get(member["obligation_id"]) or {}
        status = obligation.get("status")
        seeds = repeats.get(member["obligation_id"], {})
        if status in ACTIVE:
            in_flight.append(member["member_id"])
        elif status != "complete":
            incomplete.append({"member_id": member["member_id"], "reason": f"seed0_L_{status}"})
        elif set(rule["dispatched_seeds"]) - set(seeds):
            reason = refused.get(member["member_id"])
            if reason:
                # A member whose repeats were refused never stalls the whole panel.
                incomplete.append({"member_id": member["member_id"], "reason": f"repeat_dispatch_refused: {reason}"})
            else:
                awaiting.append(member["member_id"])
        elif any(r["status"] in ACTIVE for _, r in seeds.values()):
            in_flight.append(member["member_id"])
        elif any(r["status"] != "complete" for _, r in seeds.values()):
            incomplete.append({"member_id": member["member_id"], "reason": "evaluator_seed_repeat_incomplete",
                               "observation_ids": sorted(oid for oid, r in seeds.values() if r["status"] != "complete")})
        else:
            complete.append(member)
    charged = sum(a.get("charged_gpu_h", 0.) for r in records(state).values() for a in r.get("attempts", []))
    return {"status": "in_progress" if in_flight or awaiting else "stable", "rule": rule,
            "members_total": len(panel["members"]), "complete": [m["member_id"] for m in complete],
            "complete_members": complete, "incomplete": incomplete, "in_flight": in_flight,
            "awaiting_dispatch": awaiting, "unresolved": panel["unresolved"],
            "repeats": {"total": len(records(state)), "charged_gpu_h": charged}}


def panel_signature(state, coverage) -> str:
    """Content of the stable panel (members and their exact receipts): a new receipt only when it changes."""
    repeats = _by_member(state)
    complete = []
    for member in coverage.get("complete_members", []):
        obligation = state["obligations"][member["obligation_id"]]
        complete.append([member["member_id"], obligation.get("receipt_ref"),
                         sorted([seed, (r.get("receipt") or {}).get("sha256")]
                                for seed, (_, r) in repeats.get(member["obligation_id"], {}).items())])
    return digest({"complete": complete, "incomplete": coverage.get("incomplete", []),
                   "unresolved": coverage.get("unresolved", [])})


_ATTEMPTED: dict = {}  # archive root -> panel signature already assessed in this process (no rebuild per loop)


def build_receipt(adapter, state=None) -> dict:
    """Calibration receipt from the complete members, or a status explaining why not."""
    from ..schemas import ResultRecord
    from .calibration import calibration_receipt, delta_redesign_entry, resolve_control_arm, sigma_eval_entry
    from .profiles import profile_digest, campaign_profile
    state = state if state is not None else adapter.ledger.read()
    coverage = assess(adapter, state)
    if coverage["status"] != "stable":
        return {"status": coverage["status"], "coverage": coverage}
    rows = {}
    results = list(adapter.archive.iter_records(ResultRecord))
    for row in results:
        rows.setdefault(row.result_id, row)
    observed, failures = {}, []
    for member in coverage["complete_members"]:
        try:
            observed[member["member_id"]] = _observations(adapter, state, member, rows)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"member_id": member["member_id"], "reason": f"{type(exc).__name__}: {exc}"[:300]})
    sigma, delta = [], []
    for member in coverage["complete_members"]:
        values = observed.get(member["member_id"])
        if values is None:
            continue
        try:
            sigma.append(sigma_eval_entry(member["member_id"], values))
        except ValueError as exc:
            failures.append({"member_id": member["member_id"], "reason": f"sigma_eval: {exc}"[:300]})
            continue
        if member["role"] != "matched_lambda0":
            continue
        parent = observed.get(f"parent:{member['origin_parent_key']}")
        if parent is None:
            failures.append({"member_id": member["member_id"], "reason": "parent_member_incomplete"})
            continue
        try:
            arm = resolve_control_arm(adapter.archive.root, design_key=member["design_key"], ledger_state=state,
                                      archive_results=results, origin=adapter.origin)
            delta.append(delta_redesign_entry(member["member_id"], parent, values, control_arm=arm))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"member_id": member["member_id"], "reason": f"Delta_redesign: {exc}"[:300]})
    if not sigma or not delta:
        return {"status": "insufficient_panel", "coverage": coverage, "failures": failures,
                "reason": "needs at least one complete sigma_eval member and one complete parent/lambda0 pair"}
    profile_name = getattr(adapter, "observation_profile", "canonical_af2_target_aligned")
    profile = campaign_profile(profile_name, adapter.config.get("proton"))
    current = blinding.view(state)
    prospective = current["status"] == "blinded_pending_tau_freeze"
    manifest = {"lambda_positive_included": False,
                "selection": ("controller panel rule recorded in the ledger "
                              + ("while lambda>0 results are blinded" if prospective else
                                 f"(blinding status {current['status']}: lambda>0 results were or are visible)")
                              + ": Stage A parents + matched lambda0 arms, evaluator seeds [0,1,2]"),
                "rule": coverage["rule"], "members_complete": sorted(observed),
                "members_incomplete": coverage["incomplete"] + failures,
                "members_unresolved": coverage["unresolved"], "members_total": coverage["members_total"],
                "blinding_status": current["status"],
                "lambda_positive_L_complete_withheld": current["totals"].get("L_complete", 0)}
    cost = {"evaluator_seed_repeats_charged_gpu_h": coverage["repeats"]["charged_gpu_h"],
            "evaluator_seed_repeats": coverage["repeats"]["total"], "cost_lane": "ph",
            "seed0": "canonical L of each member, charged once as canonical L (not repeated)"}
    receipt = calibration_receipt(sigma_eval=sigma, delta_redesign=delta, observation_profile=profile_name,
                                  evaluator_profile_sha256=digest(adapter.evaluator),
                                  target_profile_sha256=digest(adapter.target_profile),
                                  solver_profile_sha256=profile_digest(profile),
                                  panel_manifest=manifest, cost=cost)
    return {"status": "ready", "receipt": receipt, "coverage": coverage, "failures": failures}


def receipts_root(archive_root) -> Path:
    return Path(archive_root).joinpath(*RECEIPTS_DIR)


def write_receipt(adapter, state=None) -> dict:
    """Write and ledger-record the receipt when the panel is stable and it changed."""
    from ..af2_observation import file_sha256
    from ..identity import exclusive_lock
    state = state if state is not None else adapter.ledger.read()
    coverage = assess(adapter, state)
    if coverage.get("status") != "stable":
        return {"status": coverage.get("status"), "coverage": {k: coverage.get(k) for k in (
            "status", "members_total", "complete", "incomplete", "in_flight", "awaiting_dispatch")}}
    signature = panel_signature(state, coverage)
    known = (blinding.section(state) or {}).get("calibration_receipts", [])
    if known and known[-1].get("panel_signature") == signature:
        return {"status": "unchanged", **{k: known[-1].get(k) for k in ("receipt_id", "sha256", "path")}}
    root = str(adapter.archive.root)
    if _ATTEMPTED.get(root, (None,))[0] == signature:
        return _ATTEMPTED[root][1]
    built = build_receipt(adapter, state)
    if built["status"] != "ready":
        out = {k: v for k, v in built.items() if k != "coverage"}
        out["coverage"] = {k: built["coverage"].get(k) for k in ("status", "members_total", "complete",
                                                                 "incomplete", "in_flight", "awaiting_dispatch")}
        _ATTEMPTED[root] = (signature, out)
        return out
    receipt = built["receipt"]
    directory = receipts_root(adapter.archive.root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{receipt['receipt_id']}.json"
    with exclusive_lock(directory / ".lock"):
        if path.exists():
            if json.loads(path.read_text()) != receipt:
                raise ValueError("Immutable calibration receipt changed")
        else:
            atomic_json(path, receipt)
    entry = {"receipt_id": receipt["receipt_id"], "sha256": file_sha256(path), "path": str(path),
             "complete_members": len(receipt["panel_manifest"]["members_complete"]),
             "seed_variability_informative": receipt["seed_variability_informative"],
             "panel_signature": signature}
    new = not any(r["receipt_id"] == entry["receipt_id"] for r in known)
    if new:
        blinding.record_calibration_receipt(adapter.ledger, entry)
        print(f"[ph_tau] calibration receipt {entry['receipt_id']} ({entry['complete_members']} panel members, "
              f"seed_variability_informative={entry['seed_variability_informative']}) written: {path}. "
              "tau is an operator decision: trex campaign tau-freeze --archive <archive> --receipt "
              f"{path} --tau '{{\"pLDDT\": ..., \"ipTM\": ..., \"scRMSD\": ...}}' --reviewer ... --rationale ...",
              flush=True)
    return {"status": "written" if new else "unchanged", **entry}


def status(adapter, state=None) -> dict:
    """Compact calibration status for the evidence context and the operator."""
    state = state if state is not None else adapter.ledger.read()
    coverage = assess(adapter, state)
    if coverage.get("status") == "disabled_by_policy":
        return coverage
    return {"status": coverage["status"], "members_total": coverage["members_total"],
            "members_complete": len(coverage["complete"]), "members_incomplete": len(coverage["incomplete"]),
            "in_flight": len(coverage["in_flight"]), "awaiting_dispatch": len(coverage["awaiting_dispatch"]),
            "unresolved": len(coverage["unresolved"]), "evaluator_seed_repeats": coverage["repeats"]["total"],
            "charged_gpu_h": coverage["repeats"]["charged_gpu_h"], "cost_lane": "ph",
            "dispatch_blocked": adapter_problem(),
            "rule": {k: coverage["rule"][k] for k in ("stage", "members", "lambda0_solver_seeds",
                                                       "evaluator_seeds", "dispatched_seeds")}}


def service(adapter) -> dict | None:
    """Maintain hook: record blinded completions, dispatch repeats, write the receipt."""
    if not adapter.config.get("proton"):
        return None
    state = adapter.ledger.read()
    if blinding.section(state) is None:
        return None
    out = {"blinded": blinding.record_blinded(adapter.ledger)}
    state = adapter.ledger.read()
    rule = _rule(state)
    if not rule or not rule.get("enabled"):
        return {**out, "calibration": "disabled_by_policy"}
    if (blinding.section(state) or {}).get("freeze") is not None:
        return {**out, "calibration": "tau_frozen"}
    out["dispatch"] = dispatch(adapter)
    out["receipt"] = write_receipt(adapter)
    return out


__all__ = ["KIND", "PROTOCOL_ID", "SPEC", "SPEC_SHA256", "assess", "build_receipt", "dispatch", "members",
           "outstanding", "ph_calibration_pending", "ph_calibration_usage", "receipts_root", "records", "service",
           "status", "write_receipt"]
