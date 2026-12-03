"""Paired observations for both Claude roles; no composite pH prediction.

Each paired group is verified independently: an integrity failure in one
group is reported as that group's ``unavailable`` status with its reason and
never aborts the snapshot. Expansion status comes only from a verified
frozen tau manifest and the four expansion-eligibility conditions
(``trex.proton.retention.expansion_eligibility``) per lambda>0 arm.

One result-id index serves the whole projection and raw AF2 re-verification is
memoized by exact file identity. Executed groups stay visible after
a Proton source change: staleness gates future execution only. They also
stay visible after the parent's admission evidence changes: the parent
registration is checked for integrity only and ``parent_admission_current`` says
whether its admission evidence is still current.

While the campaign ledger blinds lambda>0 results (prospective tau,
``trex.proton.blinding``), a lambda>0 arm shows its completion status only: no
L metrics, receipt ref, child geometry, retention, L contrast or expansion. The
native design outputs (sequence, edits, Potts scores, token states) stay visible.
Every arm reports its non-center acid-state tokens (diagnostic only).
"""
from __future__ import annotations

from pathlib import Path

from ..identity import RecordRef, digest
from ..schemas import to_jsonable
from ..proton import cache
from ..proton.contracts import paired_arms, arm_key, family_stage
from ..proton.registry import load_plan, checked_json, geometry_status
from ..proton.retention import (structural_retention, matched_contrast, within_group_pareto,
                                expansion_eligibility)


def _scores(native: dict, spread: dict) -> dict:
    final = native.get("final_potts_energy", native.get("whole_system_H"))
    parts = native.get("interface_linkage_diagnostic") or {}
    out = {"H_stab": native["H_stab"], "final_potts_energy": final,
           "final_potts_energy_source": ("receipt" if "final_potts_energy" in native
                                         else "legacy_whole_system_H_alias"),
           "selective_energy": native["selective_energy"],
           "interface_linkage_diagnostic": parts,
           "S_self": native.get("S_self", parts.get("self")),
           "S_binder_neighbors": native.get("S_binder_neighbors", parts.get("binder_neighbors")),
           "S_target_neighbors": native.get("S_target_neighbors", parts.get("target_neighbors")),
           "standardized_delta_H_stab": native["standardized_delta_H_stab"],
           "standardized_delta_selective": native["standardized_delta_selective"]}
    # A z value on an uninformative (empty/floored) spread is a unit artefact.
    for axis, key in (("stability", "standardized_delta_H_stab"), ("selective", "standardized_delta_selective")):
        informative = spread.get(f"{axis}_axis_informative")
        if informative is not True:
            out[key + "_raw_uninformative_or_unverified"] = out[key]
            out[key] = None
        out[key + "_spread_status"] = spread.get(f"{axis}_axis")
    return out


def _spread(adapter, plan, plan_body):
    from ..proton.plans import legacy_spread_flags
    spec = plan.get("normalization_diagnostics")
    if spec:
        value = checked_json(spec["path"], spec["sha256"])
        if value.get("comparison_group_id") != plan["comparison_group_id"]:
            raise ValueError("Normalization diagnostics belong to another group")
        return value
    return legacy_spread_flags(plan_body["normalization"])


def _child_geometry(adapter, record, frozen) -> str | None:
    from ..observations.geometry import review_required
    if not review_required(adapter.config):
        return None
    subjects = [record.artifacts.get("pdb_sha256"), frozen.get("file_sha256")]
    status = geometry_status(adapter.archive.root, subject_sha256s=[s for s in subjects if s],
                             target_profile_sha256=digest(adapter.target_profile))
    if status["status"] == "review_required" and status["reason"] == "no_bound_geometry_review":
        return "unresolved"
    return status["status"]


def _tau(adapter, state=None):
    from ..proton.calibration import tau_status
    from ..proton.profiles import profile_digest, campaign_profile
    profile_name = getattr(adapter, "observation_profile", "canonical_af2_target_aligned")
    proton = adapter.config.get("proton") or {}
    profile = campaign_profile(profile_name, proton)
    return tau_status(adapter.archive.root, observation_profile=profile_name,
                      solver_profile_sha256=profile_digest(profile),
                      evaluator_profile_sha256=digest(adapter.evaluator),
                      target_profile_sha256=digest(adapter.target_profile),
                      allow_retrospective=proton.get("allow_retrospective_tau", False),
                      ledger_state=state if state is not None else adapter.ledger.read())


def _pinned_tokens(plan, plan_body):
    """Pinned starting tokens of the binder positions from the frozen preparation context (or None)."""
    spec = plan.get("preparation_context")
    if not spec:
        return None
    try:
        context = checked_json(spec["path"], spec["sha256"])
        names, pinned = context["token_names"], plan_body["pinned_assignment"]
        return [names[pinned[position]] for position in context["binder_positions"]]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _acid_state(native, plan_body, pinned):
    """Per-arm non-center acid-state diagnostic: recomputed from the receipt's token sequence when present."""
    from ..proton.plans import center_map, noncenter_acid_state_tokens
    tokens = native.get("token_sequence")
    recorded = native.get("noncenter_acid_state_tokens")
    if tokens is None:
        return recorded if recorded is not None else {"status": "unavailable_no_token_sequence_in_receipt"}
    value = noncenter_acid_state_tokens(tokens, center_binder_positions=list(center_map(plan_body)),
                                        designable_binder_positions=plan_body["designable_binder_positions"],
                                        pinned_tokens=pinned, desired_direction=plan_body.get("desired_direction"))
    if recorded is not None:
        strip = lambda v: [(p["binder_position"], p["token"]) for p in v.get("positions", [])]  # noqa: E731
        if strip(recorded) != strip(value):
            # A diagnostic disagreement is reported, never an integrity failure of the group.
            return {**value, "status": "inconsistent_with_receipt_token_sequence", "recorded": recorded}
        return recorded
    return value


BLINDED = "blinded_pending_tau_freeze"


def _blind(arm):
    """Withhold every L-derived field of a blinded lambda>0 arm; keep completion and design outputs."""
    arm.update(canonical_evaluation_metrics=None, canonical_evaluation_blinded=True, child_geometry=BLINDED)
    for key in ("canonical_evaluation_receipt_ref", "evaluation_key", "L_report_sha256"):
        arm.pop(key, None)


def _coverage(adapter, state, batch, arms) -> dict:
    """Ledger coverage plus the pH-lane completeness in which an archived
    inadmissible (over-cap) arm is terminal, not missing: such an
    arm never has a structure, so it can never become a ledger final row."""
    summary = adapter.ledger._batch_summary(state, batch["candidate_id"])
    inadmissible = sorted(a["design_key"] for a in arms if a["native_status"] == "inadmissible")
    # The ledger excludes the inadmissible arms it recorded; here only arms the
    # archive confirms inadmissible are terminal, so a ledger record whose archived
    # row no longer verifies is missing again.
    unresolved = (set(summary.get("paired_missing_design_keys", [a["design_key"] for a in arms]))
                  | set(summary.get("paired_inadmissible_design_keys", [])))
    missing = sorted(unresolved - set(inadmissible))
    return {**summary, "inadmissible_design_keys": inadmissible,
            "paired_missing_design_keys_excluding_inadmissible": missing,
            "paired_L_complete_excluding_inadmissible": bool(
                summary.get("batch_sealed") and summary.get("tranche_evaluation_complete") and not missing)}


def _group(adapter, state, batch, results, by_design_key, tau, index=None, blinded=None):
    group = batch["paired_group_id"]
    blinded = blinded or {"active": False, "obligations": set(), "groups": {}}
    plan, parent = load_plan(adapter, group, index=index, execution=False)
    plan_body = checked_json(plan["plan_path"], plan["plan_sha256"])
    frozen_baseline = plan.get("pinned_baseline")
    baseline = checked_json(frozen_baseline["path"], frozen_baseline["sha256"]) if frozen_baseline else None
    spread = _spread(adapter, plan, plan_body)
    pinned = _pinned_tokens(plan, plan_body)
    arms = []
    for arm in paired_arms():
        key = arm_key(group, arm)
        row = next((r for r in batch["final_rows"] if r.get("design_key") == key), None)
        view = {**arm, "comparison_group_id": group, "design_key": key, "native_status": "not_observed", "canonical_evaluation_status": "not_observed",
                "canonical_evaluation_metrics": None, "native_receipt": None, "full_ecd_observation": None}
        if row is None and key in by_design_key:
            # Inadmissible terminal output; sequence/edits kept, never measured.
            record = by_design_key[key]
            native = checked_json(record.artifacts["proton_receipt"], record.artifacts["proton_receipt_sha256"])
            if native["design_key"] != key or native["status"] != "inadmissible":
                raise ValueError("Inadmissible receipt attached to wrong arm")
            view.update(native_status="inadmissible", canonical_evaluation_status="not_admitted",
                        inadmissible_reason=native["inadmissible_reason"],
                        canonical_sequence=native["canonical_sequence"], molecule_key=native["molecule_key"],
                        actual_mutations=native["canonical_edits"], canonical_edit_count=native["canonical_edit_count"],
                        canonical_edit_cap=native["canonical_edit_cap"],
                        native_receipt={"path": record.artifacts["proton_receipt"],
                                        "sha256": record.artifacts["proton_receipt_sha256"]},
                        scores=_scores(native, spread),
                        noncenter_acid_state_tokens=_acid_state(native, plan_body, pinned))
        if row is not None:
            ref = RecordRef(**row["source_ref"])
            record = results[ref.local_id]
            if ref.archive_id != adapter.origin or digest(to_jsonable(record)) != ref.row_sha256:
                raise ValueError("Paired source row changed")
            artifact = record.artifacts
            native = checked_json(artifact["proton_receipt"], artifact["proton_receipt_sha256"])
            if native["design_key"] != key or native["comparison_group_id"] != group:
                raise ValueError("Native paired receipt attached to wrong arm")
            view.update(native_status="complete", source_ref=row["source_ref"],
                canonical_sequence=native["canonical_sequence"], molecule_key=native["molecule_key"],
                actual_mutations=native["canonical_edits"], canonical_edit_count=native["canonical_edit_count"],
                native_receipt={"path": artifact["proton_receipt"], "sha256": artifact["proton_receipt_sha256"]},
                scores=_scores(native, spread),
                noncenter_acid_state_tokens=_acid_state(native, plan_body, pinned))
            oid = row.get("obligation_id")
            if oid and oid in blinded["obligations"]:
                # Blinded: the result exists (completion is shown); its values stay withheld.
                obs = state["obligations"][oid]
                view.update(canonical_evaluation_status=obs["status"], canonical_primary=obs.get("canonical_primary", True))
                _blind(view)
            elif oid:
                obs = state["obligations"][oid]
                view.update(canonical_evaluation_status=obs["status"], evaluation_key=obs["evaluation_key"],
                    canonical_evaluation_receipt_ref=obs["receipt_ref"], canonical_primary=obs.get("canonical_primary", True))
                if obs["status"] == "complete":
                    rr = RecordRef(**obs["receipt_ref"])
                    result = results[rr.local_id]
                    if rr.archive_id != adapter.origin or digest(to_jsonable(result)) != rr.row_sha256:
                        raise ValueError("Paired L receipt reference mismatch")
                    path = Path(result.artifacts["af2_report_path"])
                    report, raw = cache.verified_observation(path, result.artifacts.get("af2_report_sha256"))
                    # The arm's L: its own seed, its parent's L model (seed 0, model_1 under seed zero).
                    expectation = getattr(adapter, "l_report_expectation", None)
                    adapter._verify_evaluator(report, **(expectation(oid, state) if expectation else {}))
                    frozen = row["frozen_input"]
                    if (report["execution_input"]["input_sha256"] != frozen["file_sha256"] or
                        report["metric_audit"]["metric_reference_sha256"] != frozen["reference_sha256"]):
                        raise ValueError("Paired L input/reference mismatch")
                    view["canonical_evaluation_metrics"] = {"pLDDT": raw["plddt"]*100, "iPAE": raw["i_pae"],
                                         "scRMSD": raw["binder_scrmsd_ca"], "ipTM": report["metrics"].get("iptm")}
                    view["L_report_sha256"] = cache.sha256(path)
                    geometry = _child_geometry(adapter, result, frozen)
                    if geometry is not None:
                        view["child_geometry"] = geometry
        arms.append(view)
    controls = {a["solver_seed"]: a for a in arms if a["lambda"] == 0}
    parent_L = parent["admission"]["raw_L"]
    terminal = all(a["native_status"] in {"complete", "inadmissible"} for a in arms)
    complete = [a for a in arms if a["native_status"] == "complete"]
    pareto = (within_group_pareto(group, complete) if terminal and complete else
              {"status": "incomplete_native_group", "expansion_authorized": False})
    if terminal:
        pareto["excluded_inadmissible"] = sorted(a["design_key"] for a in arms if a["native_status"] == "inadmissible")
    front = set(pareto.get("nondominated_hypotheses", [])) if terminal and complete else None
    tau_values = tau["tau"] if tau["expansion_enabled"] else None
    parent_molecule = (parent.get("identity") or {}).get("molecule_key")
    for arm in arms:
        arm["matched_lambda0_contrast"] = matched_contrast(arm, controls[arm["solver_seed"]])
        if arm.get("canonical_evaluation_blinded"):
            withheld = {"status": BLINDED, "unblind_condition": "operator tau freeze manifest bound in the ledger"}
            arm["retention_diagnostic"] = dict(withheld)
            arm["matched_lambda0_contrast"]["canonical_evaluation_delta"] = None
            arm["matched_lambda0_contrast"]["L_delta_status"] = BLINDED
            arm["expansion_eligibility"] = {**withheld, "schema": "trex.proton-expansion-eligibility.v1",
                                            "design_key": arm["design_key"], "eligible": False,
                                            "lease_granted": False, "experimental_pH_selectivity": "unmeasured"}
            continue
        arm["retention_diagnostic"] = structural_retention(parent_L, arm["canonical_evaluation_metrics"], tau=tau_values)
        from ..observations.geometry import review_required
        arm["expansion_eligibility"] = expansion_eligibility(
            arm=arm, parent_L=parent_L, parent_molecule_key=parent_molecule, tau_status=tau,
            child_geometry=(arm.get("child_geometry", "unresolved") if review_required(adapter.config) else None),
            contrast=arm["matched_lambda0_contrast"],
            pareto_nondominated=None if front is None else arm["design_key"] in front)
    center = plan_body["chosen_site"] if "chosen_site" in plan_body else plan_body["chosen_sites"]
    return {"comparison_group_id": group, "center_plan_id": group,
        "parent_ref": parent["local_ref"], "parent_registration_id": plan["parent_id"],
        "parent_molecule_key": parent_molecule,
        "origin_parent_key": plan.get("origin_parent_key") or parent.get("origin_parent_key"),
        "parent_admission": parent["admission"],
        # The admission recorded at registration is shown; whether its evidence is still
        # current (a later geometry review, qualification or policy change) is stated, not hidden.
        "parent_admission_current": parent.get("parent_admission_current", True),
        **({"parent_admission_change": parent["parent_admission_change"]}
           if "parent_admission_change" in parent else {}),
        "original": {"L": parent_L, "full_ecd_geometry": parent["full_ecd_geometry"]},
        "pinned_baseline": baseline, "family": plan["family"], "stage": family_stage(plan["family"]),
        "desired_direction": plan_body.get("desired_direction"),
        # One source: tokens/mechanism of the frozen solver profile (``profiles.tokens``, the
        # derivation ``decision_context.proton_semantics`` uses), verified equal to this plan's
        # recorded tokens by ``profiles.plan_profile``.
        **_semantics(plan_body),
        "solver_profile_id": plan_body.get("solver_profile_id", "proton_acidic_on_target_frame"),
        # A prediction-encoded group names its versioned context (absent = design pose).
        **({"encoding_context": plan_body["encoding_context"]} if plan_body.get("encoding_context") else {}),
        "center": center, "mask": plan_body["designable_binder_positions"],
        "normalization": {**plan_body["normalization"], "spread_flags": spread},
        "arms": arms, "pareto_diagnostic": pareto,
        "coverage": _coverage(adapter, state, batch, arms),
        "experimental_pH_selectivity": "unmeasured", "expansion_enabled": bool(tau["expansion_enabled"]),
        "tau_status": tau,
        "retention_and_Pareto_status": ("frozen_tau_section_9_2_evaluated" if tau["expansion_enabled"]
                                        else tau["status"]),
        "blinding": _blinding_view(blinded, group, arms),
        "noncenter_acid_state_tokens": {
            "by_arm": [{"lambda": a["lambda"], "solver_seed": a["solver_seed"],
                        **{k: (a.get("noncenter_acid_state_tokens") or {}).get(k)
                           for k in ("count", "designable_count", "introduced_count")}}
                       for a in arms if a.get("noncenter_acid_state_tokens")],
            "tokens_considered": ["HIS-P", "ASP-P", "GLU-P"], "role": "diagnostic_not_a_gate_or_score",
            "meaning": ("Non-center binder positions holding protonated His/Asp/Glu tokens per arm (the frozen "
                        "mask allows them); compare with the matched lambda0 arm, not across parents.")}}


def _semantics(plan_body) -> dict:
    """Center tokens/mechanism of the plan's frozen solver profile; a plan whose recorded tokens
    do not verify shows None (never a profile guess) and the reason, and its group stays visible."""
    from ..proton.profiles import plan_profile, tokens
    try:
        value = plan_profile(plan_body)
        return {"center_tokens": tokens(value, plan_body["family"]),
                "mechanism_hypothesis": value["mechanism_hypothesis"]}
    except (KeyError, TypeError, ValueError) as exc:
        return {"center_tokens": None, "mechanism_hypothesis": None,
                "center_tokens_status": f"plan_tokens_unverified: {type(exc).__name__}: {exc}"[:200]}


def _blinding_view(blinded, group, arms):
    from ..proton.blinding import MEANING, unblind_condition
    counts = blinded.get("groups", {}).get(group)
    withheld = sum(bool(a.get("canonical_evaluation_blinded")) for a in arms)
    if not blinded.get("active"):
        return {"status": blinded.get("status", "not_configured"), "lambda_positive_values_withheld": False}
    return {"status": BLINDED, "lambda_positive_values_withheld": True, "arms_withheld": withheld,
            "lambda_positive_counts": counts, "unblind_condition": unblind_condition(), "meaning": MEANING}


def paired_evidence(adapter, *, index=None):
    from ..proton.blinding import view as blinding_view
    state = adapter.ledger.read()
    blinded = blinding_view(state)
    index = index if index is not None else cache.result_index(adapter.archive)
    results = {rid: rows[-1] for rid, rows in index.items()}
    by_design_key = {r.bins["proton_design_key"]: r for r in results.values()
                     if r.bins.get("proton_arm_status") == "inadmissible" and r.bins.get("proton_design_key")}
    try:
        tau = _tau(adapter, state)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        tau = {"status": "unavailable", "tau": None, "expansion_enabled": False, "frozen": False,
               "reasons": [f"{type(exc).__name__}: {exc}"]}
    from .tranches import never_started
    groups = []
    for batch in state["batches"].values():
        if batch.get("admission_mode") != "paired_block" or never_started(batch):
            continue  # A released never-started block carries no evidence; its group may be re-reserved
        try:
            groups.append(_group(adapter, state, batch, results, by_design_key, tau, index=index, blinded=blinded))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            groups.append({"comparison_group_id": batch["paired_group_id"], "center_plan_id": batch["paired_group_id"],
                "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                "arms": [], "coverage": {"paired_canonical_evaluation_complete": False},
                "experimental_pH_selectivity": "unmeasured", "expansion_enabled": False,
                "retention_and_Pareto_status": "integrity_failure_unavailable"})
    return groups
