"""Shared campaign evidence, capability and execution context for the T-REX controller."""
from __future__ import annotations
from ..campaign_profiles import modern_reasoning, STRUCTURAL_GOAL_PROFILE, complexa_inline_profile

import json
import copy
import os
import time
from pathlib import Path

from .. import campaign_contract
from ..af2_observation import file_sha256
from ..document_formats import document_schema
from .deadline import PlanningDeadlineReached, check_planning_work
from ..candidate_hypotheses import candidate_hypothesis_ids
from ..identity import EvidenceSnapshot, RecordRef, atomic_json, digest, validated_snapshot_id
from ..methods.spec import OPTIONAL_LANE_FAMILIES  # noqa: F401 - re-export (one lane definition)
from ..schemas import EVIDENCE_CONTROLLER_ONLY_FIELDS, EvidenceSummary, HypothesisCard, ResultRecord, SupervisorDecision, LLMCallRecord, to_jsonable, hypothesis_comparison_refs, hypothesis_parent_refs, hypothesis_proposals, hypothesis_description


_PLUGIN_PARAMETER_NOTES = {
    "rfd4_proteina": {
        "backbone_tsr_k": "Larger k sharpens backbone sampling more; k=1 leaves it unsharpened.",
        "latent_tsr_k": "The same sharpening scale applied independently to sequence and side-chain latents.",
    },
    "pxdesign": {"return_topk": "Limits ranked outputs sent for canonical evaluation. Native generation and scoring still process the raw samples."},
    "esmfold2_design": {"optimization_steps": "Optimization iterations; the temperature schedule spans the selected number of steps."},
    "bindcraft2": {
        "sequence_candidates": "Sequence proposals per trajectory.",
        "number_of_final_designs": "Accepted-design goal across trajectories; the number of attempts can be larger.",
    },
}


def _require_untabled_overrides(domains, bounds, defaults):
    """Make a narrowed setting explicit when the backend has no declared omission value."""
    from ..methods.official_defaults import _admits
    missing = object()
    for name, rule in domains.items():
        baseline = bounds.get(name)
        if (not baseline or name in defaults or rule.get("required")
                or name in {"binder_length", "target_length_min", "target_length_max"}):
            continue  # Lengths have a separate campaign-to-worker resolution contract.
        if baseline.kind == "enum":
            covered = all(_admits(rule, v) for v in baseline.values)
        elif "enum" in rule:
            choices = {v for v in rule["enum"] if baseline.admits(v)}
            covered = baseline.integer and len(choices) == baseline.high - baseline.low + 1
        else:
            covered = (all(_admits(rule, v) for v in (baseline.low, baseline.high))
                       and (baseline.integer or rule.get("type") != "integer"))
        if not covered:
            rule["required"] = True
            fixed = campaign_contract.fixed_native_value(rule, otherwise=missing)
            if fixed is not missing:
                rule["const"] = fixed


def capabilities(adapter) -> dict:
    """Project verified execution contracts and optional certification from the resolver.

    The resolver checks the campaign method selection and freezes
    ``resolved_methods.json`` on first use; a changed resolution on resume is
    an error. Certification-required Proton profiles keep their receipt
    validation through ``_proton_capability``.
    """
    from ..methods.resolve import RESOLVED_METHODS_FILE, resolve_campaign
    from ..proton.parent_policy import configured as parent_criteria
    resolved = resolve_campaign(adapter)
    from ..campaign_objective import selected_goal_features
    selected = selected_goal_features(adapter.config.get('campaign') or {}, target_id=adapter.target.target_id)
    out = {}
    for family, method in resolved.configured():
        if family == PROTON_FAMILY and 'proton' not in selected:
            continue
        from ..qualification.policy import required
        if family == PROTON_FAMILY and required(adapter.config):
            out[family] = _proton_capability(adapter, resolved.capability_registry(), method.binding_config())
            out[family]["parent_criteria"] = parent_criteria(adapter.config)
            continue
        out[family] = method.snapshot_entry()
        from ..methods.official_defaults import fixed_by_trex
        fixed = fixed_by_trex(family, observation_profile=getattr(adapter, "observation_profile", None))
        if fixed and isinstance(out[family].get("native_parameters"), dict):
            # Set by T-REX under this observation profile: never a launch parameter, even when the
            # method's qualified domain lists it.
            out[family]["native_parameters"] = {name: rule for name, rule in out[family]["native_parameters"].items()
                                                if name not in fixed}
        from ..length_policy import request_mode
        if out[family]["executable"] and request_mode(family) == "exact":
            from ..length_policy import LENGTHS_PER_TARGET, LengthPolicyError, exact_length_proposal_rule
            params = out[family]["native_parameters"]
            try:
                params["binder_length"] = exact_length_proposal_rule(
                    family, adapter.config, adapter.target.target_id, LENGTHS_PER_TARGET, params.get("binder_length"))
            except LengthPolicyError as exc:
                out[family].update(executable=False, unavailable_reason=str(exc))
        if family == PROTON_FAMILY:
            from ..proton.profiles import campaign_profile, profile_metadata
            profile = campaign_profile(adapter.observation_profile, adapter.config.get("proton"))
            out[family].update(solver_profile_id=profile["profile_id"],
                desired_direction=profile["desired_direction"], native_setup=profile_metadata(profile),
                parent_admission_policy=(adapter.config.get("proton") or {}).get("geometry_admission_policy"),
                parent_criteria=parent_criteria(adapter.config),
                availability="available" if out[family]["executable"] else "unavailable",
                unavailable_class=None if out[family]["executable"] else "recoverable")
        elif family == 'arcrefine':
            from ..arcrefine_adapter import configured_native_parameters, REVISION
            native = configured_native_parameters()
            out[family]['native_setup'] = {
                'native_parameters': native,
                'defaults_owner': 'pinned official ArcRefine structural_carryover.config.Config',
                'upstream_revision': REVISION,
                'num_samples': native.get('num_samples', 4),
                'num_samples_meaning': 'Boltz samples per optimization gradient',
                'final_output_count': 1}
        if not out[family]["executable"] and "unavailable_reason" not in out[family]:
            out[family]["unavailable_reason"] = unavailable_reason(method)
        defaults = omitted_parameter_defaults(family) or {}
        spec = getattr(method, "spec", None)
        if (out[family]["executable"] and getattr(spec, "role", None) in {"generator", "seq_redesign"}
                and not method.lane_level):
            rules = out[family]["native_parameters"]
            parameters = spec.parameters
            # Generic native workers execute manifest defaults. BindCraft2's adapter
            # explicitly uses its registered sequence count; other custom budget
            # estimates alone do not specify a worker's omitted setting.
            if parameters.native_api_source.startswith("manifest:") or family == "bindcraft2":
                for name, value in parameters.start_values.items():
                    if name in rules:
                        defaults.setdefault(name, {"initial": value, "source": "registered method default"})
            for name, note in _PLUGIN_PARAMETER_NOTES.get(family, {}).items():
                if name in rules:
                    rules[name]["description"] = " ".join(filter(None, (rules[name].get("description"), note)))
            _require_untabled_overrides(rules, parameters.search_bounds, defaults)
        if defaults:
            out[family]["omitted_parameter_defaults"] = defaults
        out[family].update(receipt_notes(method))
        if "runtime_evidence" not in out[family]:
            reference = runtime_reference(family)
            if reference is not None:
                out[family]["runtime_evidence"] = reference
        model = refinement_cost_model(family)
        if model is not None:
            out[family]["refinement_cost_model"] = model
    root = getattr(getattr(adapter, "archive", None), "root", None)
    if root is not None:
        resolved.freeze(Path(root) / RESOLVED_METHODS_FILE)
    if PROTON_FAMILY in out:
        from .cpu_workers import native_cpu_threads
        out[PROTON_FAMILY].setdefault('native_setup', {}).update(
            native_resource='cpu', gpu_slots_used=0, cpu_capacity_threads=native_cpu_threads(),
            cpu_threads_per_request=(adapter.config.get('proton') or {}).get('center_preparation', {}).get('cpu_threads', 1),
            resource_lease_semantics='max_worker_gpu_h/resource_increment.gpu_h names carry native wall-hours; '
                'native GPU charge is zero, CPU charge is allocated threads times wall-hours. AF2 uses separate GPU attempts.')
    for entry in out.values():
        entry.pop("resource_class", None)  # registry label, not a cost measurement
    return out


RUNTIME_REFERENCE_FILE = Path(__file__).resolve().parents[1] / "data" / "config" / "trex" / "runtime_reference_v1.json"


def runtime_reference(family) -> dict | None:
    """Reference ``runtime_evidence`` (measured launches of earlier campaigns) for a method whose
    capability has no receipt evidence, under ``a5x_decision_rules``: without it the LLM would set
    leases without knowing how long a tool takes or whether it returns finals before it finishes.
    Same validated format as a receipt's; shown, never a gate."""
    entry = _runtime_reference_entry(family)
    # The packaged file is validated against ``campaign_entry.runtime_evidence_document`` by
    # ``trex/tests/test_campaign_runtime_reference_evidence.py``; importing that module here would pull the controller
    # into method qualification closures.
    return None if entry is None else entry["runtime_evidence"]


def output_timing(family) -> str | None:
    """``end_only`` (finals exist only once the native run ends) or ``incremental`` under
    ``a5x_decision_rules``, from the same reference file; None when unknown."""
    entry = _runtime_reference_entry(family)
    timing = entry.get("output_timing") if entry else None
    if timing not in (None, "end_only", "incremental"):
        raise ValueError(f"Invalid output_timing for {family}: {timing!r}")
    return timing


def _runtime_reference_entry(family):
    from ..decision_rule_profiles import a5x_decision_rules
    if not a5x_decision_rules():
        return None
    return (json.loads(RUNTIME_REFERENCE_FILE.read_text()).get("families") or {}).get(family)


def receipt_notes(method) -> dict:
    """The receipt's measured ``runtime_evidence`` and written ``limitations`` for the prompts.

    Read from the receipt the resolver just verified (path + SHA256); absent fields stay absent.
    Kept here (not in ``trex.methods``) so showing them never changes a qualification pin."""
    binding = getattr(getattr(method, "qualification", None), "receipt", None)
    if binding is None:
        return {}
    path = Path(binding.path)
    if file_sha256(path) != binding.sha256:
        raise ValueError("Method qualification changed")
    receipt = json.loads(path.read_text())
    return {key: receipt[key] for key in ("runtime_evidence", "limitations") if key in receipt}


def refinement_cost_model(family: str) -> dict | None:
    """Static Complexa formulas; observed runtime is under execution_realization.by_family.

    Notes do not change qualification pins; target-frame prompts (no ``modern_reasoning``) get none.
    """
    if not modern_reasoning():
        return None
    from ..evidence.refinement_cost import static_model
    return static_model(family)


def omitted_parameter_defaults(family: str) -> dict | None:
    """What omitting a native parameter means for this launch (value used, the official
    native value and its pinned source). Kept here, like unavailable_reason, so explaining it
    never changes a method qualification pin; the table itself is trex.methods.official_defaults."""
    from ..methods.official_defaults import view
    return view(family)


def unavailable_reason(method) -> str:
    """Why a configured core method is not executable (the resolver's own facts).

    Kept here, not in ``trex.methods`` (whose sources are part of the method
    integration hash), so explaining a state never changes a qualification pin.
    """
    from ..methods.spec import thaw
    reasons = list(method.reasons)
    record = method.qualification
    cap = method.spec.capability if method.spec is not None else None
    if record is not None and not record.allowed_status:
        reasons.append(f"qualification_status={thaw(record.status)} is not allowed in this campaign mode")
    if cap is not None and not cap.runtime_bucket_id:
        reasons.append("no runtime bucket")
    return "; ".join(reasons) or "capability_not_executable"


PROTON_FAMILY = campaign_contract.PROTON_FAMILY  # one definition (trex.campaign_contract)
# Optional lanes: their drift makes the lane unavailable with a
# reason; it never blocks core campaign start, resume or planning.
# One definition: the lane policy of trex.methods.spec (MethodSpec.lane);
# ``OPTIONAL_LANE_FAMILIES`` here is a re-export for existing callers.


# Why the optional pH lane is unavailable. ``configuration`` cannot change
# without a configuration change (receipt status not allowed in this mode, plugin
# not loaded in this process); ``recoverable`` may return once files or runtime
# are restored (receipt/runtime/source drift, registry/evidence integrity, backend
# availability). tranche_controller.review_ph_reservation keys its release on it.
UNAVAILABLE_CLASSES = frozenset({"configuration", "recoverable"})


def _unavailable_proton(reason, base=None, *, unavailable_class):
    """The pH lane alone becomes unavailable; core planning continues."""
    if unavailable_class not in UNAVAILABLE_CLASSES:
        raise ValueError(f"Unknown pH lane unavailability class: {unavailable_class}")
    entry = {"qualification_status": None, "scope": None, "native_parameters": {},
             "output_bound_semantics": {}, "control_support": None, "requires_parent_pdb": True,
             "operator_id": None, "lane_id": "ph_paired_pilot", "resource_class": "diagnostic",
             "runtime_bucket_id": None, **(base or {})}
    entry.update(executable=False, availability="unavailable", unavailable_reason=reason,
                 unavailable_class=unavailable_class)
    return entry


def _proton_capability(adapter, registry, config):
    from ..proton import cache  # Runtime/source hashes memoized by exact file identity
    cap = registry.get(PROTON_FAMILY)
    try:
        receipt_path = Path(config["qualification_receipt"])
        receipt = cache.checked_json(receipt_path, config["qualification_sha256"])
        if (receipt.get("schema") != "trex.method-qualification.v1"
                or receipt.get("method_family") != PROTON_FAMILY
                or receipt.get("target_profile_sha256") != digest(adapter.target_profile)
                or receipt.get("evaluator_profile_sha256") != digest(adapter.evaluator)):
            raise ValueError("Qualification scope/profile mismatch")
        for path, sha in receipt.get("runtime_files", {}).items():
            if cache.sha256(Path(path)) != sha:
                raise ValueError("Native runtime differs from qualification")
        from ..qualification import receipts as _receipts
        if _receipts.has_closure(receipt):
            _receipts.verify_closure(receipt, sources_key="native_sources",
                                     repo_root=Path(__file__).resolve().parents[2])
        for path, sha in receipt.get("native_sources", {}).items():
            relative = Path(path)
            if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                    or relative.parts[0] not in {"trex", "plugins"}):
                raise ValueError("Invalid native source qualification path")
            if cache.sha256(Path(__file__).resolve().parents[2] / relative) != sha:
                raise ValueError("Native adapter source differs from qualification")
        from ..proton.profiles import profile_digest, profile_metadata, campaign_profile, is_default_acidic_on
        profile = campaign_profile(getattr(adapter, "observation_profile", "canonical_af2_target_aligned"), adapter.config.get("proton"))
        named = receipt.get("solver_profile_sha256")
        if named is not None and named != profile_digest(profile):
            raise ValueError("Proton qualification belongs to another solver profile/direction")
        unbound = named is None and not is_default_acidic_on(profile)
        base = {"qualification_status": receipt["status"], "qualification_sha256": config["qualification_sha256"],
                "scope": receipt["scope"], "native_parameters": receipt["native_parameters"],
                "output_bound_semantics": receipt["output_bound_semantics"],
                "control_support": receipt["control_support"], "requires_parent_pdb": True,
                "operator_id": cap.default_operator_id if cap else None,
                "lane_id": cap.default_lane_id if cap else "ph_paired_pilot",
                "resource_class": cap.default_cost_class if cap else "diagnostic",
                "runtime_bucket_id": cap.runtime_bucket_id if cap else None,
                "solver_profile_id": profile["profile_id"], "desired_direction": profile["desired_direction"],
                "native_setup": profile_metadata(profile),
                # The frozen parent admission policy (None = default rules).
                "parent_admission_policy": (adapter.config.get("proton") or {}).get("geometry_admission_policy"),
                # The receipt notes every other family shows (receipt_notes), read from
                # the receipt verified above; absent fields stay absent.
                **{key: receipt[key] for key in ("runtime_evidence", "limitations") if key in receipt}}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return _unavailable_proton(f"qualification_or_runtime_drift: {type(exc).__name__}: {exc}",
                                   unavailable_class="recoverable")
    if unbound:
        # A profile-bound lane
        # needs a receipt naming its frozen solver profile digest; only receipts for the default
        # acidic-on (target-frame) profile may omit it. The receipt was read and hash-verified, so this is
        # configuration-class (a fresh production start refuses it); an unreadable or
        # drifted receipt stays recoverable above (persistence-timed on resume).
        return _unavailable_proton("qualification_receipt_lacks_solver_profile_sha256: a "
                                   f"{profile['profile_id']} lane needs a receipt bound to its frozen solver profile",
                                   base, unavailable_class="configuration")
    if cap is None:
        # The plugin list is process environment, restored by a correct restart;
        # it is a recoverable (persistence-timed) unavailability, never an immediate release.
        return _unavailable_proton("plugin_not_loaded: TREX_BACKEND_PLUGINS lacks trex.proton.adapter:backend", base,
                                   unavailable_class="recoverable")
    allowed_status = receipt.get("status") == "qualified" or (
        receipt.get("status") == "qualification_only" and adapter.config["mode"] == "adaptive_qualification")
    if not (cap.availability in {"available", "degraded"} and cap.runtime_bucket_id and allowed_status):
        return _unavailable_proton(f"not_executable: availability={cap.availability}, "
                                   f"qualification_status={receipt.get('status')}", base,
                                   unavailable_class="recoverable" if allowed_status else "configuration")
    return {**base, "executable": True, "availability": "available", "unavailable_reason": None,
            "unavailable_class": None}


_ROOT_PREFETCH_LOCK = __import__("threading").Lock()
_ROOT_PREFETCH: dict = {}


def prefetch_root_map(adapter, tick_id: str) -> None:
    """Start this tick's structural-root clustering while its evidence is prepared.

    The thread makes the same ``_root_map(adapter)`` call on the same archive; only its start
    moves to the beginning of the tick, where it runs beside the evidence-pool clustering.
    ``_take_root_map(adapter, tick_id)`` takes the result; a prefetch of another tick is
    discarded."""
    import threading
    key = (str(adapter.archive.root), tick_id)
    box: dict = {}

    def run():
        try:
            box["value"] = _root_map(adapter)
        except BaseException:  # noqa: BLE001 - the taking tick recomputes on its own thread
            pass
    thread = threading.Thread(target=run, name=f"root-map:{tick_id}", daemon=True)
    with _ROOT_PREFETCH_LOCK:
        for other in [k for k in _ROOT_PREFETCH if k[0] == key[0]]:
            _ROOT_PREFETCH.pop(other)
        _ROOT_PREFETCH[key] = (thread, box)
    thread.start()


def _take_root_map(adapter, tick_id: str | None):
    """This tick's prefetched ``_root_map`` result, or ``_root_map(adapter)`` when none is usable.

    While the prefetch runs, the planning deadline is checked as in any planning work."""
    entry = None
    if tick_id is not None:
        with _ROOT_PREFETCH_LOCK:
            entry = _ROOT_PREFETCH.pop((str(adapter.archive.root), tick_id), None)
    if entry is not None:
        thread, box = entry
        while thread.is_alive():
            check_planning_work()
            thread.join(timeout=0.5)
        if "value" in box:
            return box["value"]
    return _root_map(adapter)


def _root_map(adapter):
    """Structural roots; absent/failed -> None (unknown, never independent)."""
    try:
        from .. import structural_roots
    except ImportError:
        return None, "structural_roots_module_absent"
    try:
        # One namespaced call contract shared with supply_signals and the export.
        return structural_roots.adapter_root_clusters(adapter), None
    except PlanningDeadlineReached:
        raise  # A cancelled decision is not an unknown root measurement.
    except Exception as exc:  # noqa: BLE001 - lane evidence only; never halts planning
        return None, f"{type(exc).__name__}: {exc}"


def _pilot_budget(adapter, state, lane):
    """Describe the frozen budget scope without imposing a preparation forecast."""
    from .tranches import shared_goal_budget
    limits = state.get('ph_limits')
    out = {'mandatory_matched_block':False, 'total_gpu_ceiling_h':state['total_gpu_h']}
    if not limits:
        return {**out, 'status':'unknown', 'separate_ph_cap':None,
                'reason':'No frozen Proton budget limits are configured'}
    if shared_goal_budget(limits):
        return {**out, 'status':'shared_campaign', 'separate_ph_cap':False,
                'meaning':'Only selected work is reserved, including its canonical evaluation.'}
    return {**out, 'status':'historical_pilot', 'separate_ph_cap':True,
            'ph_limits':dict(limits),
            'meaning':'This explicit configuration retains its recorded pH limits; '
                      'selected work and canonical evaluation must fit those limits and the campaign ceiling.'}


def proton_lane(adapter, state, *, root_map=None) -> dict:
    """Admission, registry, supply and paired evidence; every stage fails closed
    into a typed ``unavailable`` lane status instead of raising. One
    result-id index serves every stage of this projection. ``root_map`` is
    the snapshot's one ``_root_map`` result (computed once per projection)."""
    from ..proton import cache
    lane = {"status": "available", "reasons": [], "paired_groups": [], "parents": [], "plans": [],
            "unavailable_items": [], "retired_plans": [], "admission_snapshot_id": None, "supply": None,
            "roots_status": None}
    release = state.get("ph_reservation_release")
    if release:
        # A returned pH reservation admits no new pH work (the ledger refuses new paired
        # blocks), so the lane is not offered; its admissions and paired evidence stay visible.
        lane["status"] = "unavailable"
        lane["reasons"].append(f"pH_reservation_returned: {release.get('reason')}")
    roots, root_reason = root_map if root_map is not None else _root_map(adapter)
    lane["roots_status"] = "available" if roots is not None else root_reason
    from ..proton.registry import admit_campaign_parents, registry_view, supply_from_entries
    try:
        index = cache.result_index(adapter.archive)
    except Exception as exc:  # noqa: BLE001
        lane["status"] = "unavailable"
        lane["reasons"].append(f"archive_index: {type(exc).__name__}: {exc}")
        return lane
    try:
        snapshot = admit_campaign_parents(adapter, roots, ledger_state=state, index=index)
        lane["admission_snapshot_id"] = snapshot["snapshot_id"]
        lane["admission_receipt"] = snapshot
        counts = {}
        for e in snapshot["entries"]:
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        lane["admission_counts"] = counts
        # Compact view: numerically tiered parents only; every row stays in the receipt.
        lane["admissions"] = [{"parent_key": e["parent_key"], "local_ref": e["local_ref"], "canonical_evaluation_ref": e["canonical_evaluation_ref"],
                               "status": e["status"], "tier": e["tier"],
                               "geometry": (e.get("geometry") or {}).get("status"),
                               "reasons": (e.get("admission") or {}).get("reasons", []) + e["details"],
                               "lineage": e["lineage"]["status"], "root_cluster": e["root_cluster"],
                               "registration_id": e.get("registration_id")}
                              for e in snapshot["entries"] if e["tier"] in {"PH-P0", "PH-configured", "PH-P1", "PH-P2"}]
    except Exception as exc:  # noqa: BLE001
        lane["status"] = "unavailable"
        lane["reasons"].append(f"parent_admission: {type(exc).__name__}: {exc}")
    try:
        view = registry_view(adapter, roots, ledger_state=state, index=index)
        from ..proton.contracts import his_first
        # The offered center plans (context, center_plan_id enum, index) list His centers first.
        lane.update(parents=view["parents"], plans=sorted(view["plans"], key=lambda p: his_first(p.get("family"))),
                    unavailable_items=view["unavailable"], retired_plans=view["retired"])
    except Exception as exc:  # noqa: BLE001
        lane["status"] = "unavailable"
        lane["reasons"].append(f"registry: {type(exc).__name__}: {exc}")
    if lane.get("admission_receipt"):
        try:
            lane["supply"] = supply_from_entries(lane["admission_receipt"]["entries"], roots, state)
        except Exception as exc:  # noqa: BLE001 - never raises out of project()
            lane["status"] = "unavailable"
            lane["reasons"].append(f"supply: {type(exc).__name__}: {exc}")
    lane["pilot_budget"] = _pilot_budget(adapter, state, lane)
    try:
        from ..proton.preparation import status_view
        lane["stage_A_preparation"] = status_view(adapter)
    except Exception as exc:  # noqa: BLE001
        lane["stage_A_preparation"] = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    try:
        from .proton_evidence import paired_evidence
        lane["paired_groups"] = paired_evidence(adapter, index=index)
    except Exception as exc:  # noqa: BLE001
        lane["status"] = "unavailable"
        lane["reasons"].append(f"paired_evidence: {type(exc).__name__}: {exc}")
    return lane


def ph_tau_view(adapter, state, groups) -> dict:
    """Blinding counts, calibration coverage and tau status (no lambda>0 values)."""
    from ..proton import blinding
    try:
        from ..proton.tau_calibration import status as calibration_status
        calibration = calibration_status(adapter, state)
    except Exception as exc:  # noqa: BLE001 - lane evidence only; never halts planning
        calibration = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:300]}
    tau = next((g.get("tau_status") for g in groups if isinstance(g.get("tau_status"), dict)), None)
    return blinding.context_view(state, calibration=calibration, tau=tau)


def project_evidence(adapter, evidence, *, actions=None, classified_results=None,
                     spawning_actions=None, dispatch_records=None, launch_records=None, current_work=None, **projection_options):
    """Prepare decision facts before freezing their source from the same ledger state."""
    from dataclasses import fields as record_fields, replace
    from ..evidence.route_ledger import evidence_fields
    from ..schemas import ActionCandidate, DispatchRecord, LaunchDecision
    from ..evidence.refinement_cost import build as refinement_cost, by_family, FINAL_COUNT_FACTORS
    from ..execution_diagnostics import with_runtime_diagnostics

    check_planning_work()
    adapter.archive.bind_target(adapter.target.target_id)
    if type(evidence) is not EvidenceSummary:
        evidence = EvidenceSummary(**{field.name: getattr(evidence, field.name)
                                      for field in record_fields(EvidenceSummary)})
    state = adapter.ledger.read()
    summary = adapter.ledger.summary(state=state)
    from ..evidence.recent_window import bounds, validate
    recent_window = (evidence.route_ledger or {}).get('recent_window')
    if recent_window is not None:
        recent_window = validate(recent_window)
    elif evidence.recent_window_h is not None:
        recent_window = bounds(time.time(), evidence.recent_window_h)
    actions = list(adapter.archive.iter_records(ActionCandidate, copy_records=False)
                   if actions is None else actions)
    dispatch_records = list(adapter.archive.iter_records(DispatchRecord, copy_records=False)
                            if dispatch_records is None else dispatch_records)
    launch_records = list(adapter.archive.iter_records(LaunchDecision, copy_records=False)
                          if launch_records is None else launch_records)
    if classified_results is not None:
        classified_results = list(classified_results)
        if spawning_actions is None:
            from ..evidence.attribution import index_actions_by_spawned_result
            spawning_actions = index_actions_by_spawned_result(actions, classified_results)
    fields = {"route_ledger": {"status": "unavailable", "reason": "classified_results_not_supplied"},
              "family_route_accounting": {}}
    if classified_results is not None:
        try:
            fields = evidence_fields(actions, classified_results, spawning_actions, summary,
                                     {"leases": state["batches"]},
                                     near_miss_clusters=projection_options.get("near_miss_clusters"),
                                     recent_window=recent_window, su_status=evidence.foldseek_su_status)
        except Exception as exc:  # Reported evidence must not block planning.
            fields = {"route_ledger": {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:300]},
                      "family_route_accounting": {}}
    if recent_window is not None:
        fields['route_ledger']['recent_window'] = dict(recent_window)
    fields["execution_realization"] = {**(evidence.execution_realization or {}),
                                       }
    caps = capabilities(adapter)
    execution = fields['execution_realization']
    if modern_reasoning():
        try:
            aggregate = refinement_cost(caps, dispatch_records, state["batches"])
            diagnostics = by_family(aggregate) if aggregate else {}
        except Exception as exc:  # Runtime evidence is advisory, never an execution veto.
            diagnostics = {family: {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:300]}
                           for family in FINAL_COUNT_FACTORS if family in caps}
        execution = with_runtime_diagnostics(execution, diagnostics, clear_families=FINAL_COUNT_FACTORS)
    fields['execution_realization'] = execution
    prepared = replace(evidence, **fields, evaluation_state=summary)
    context, prepared = _project(adapter, prepared, classified_results=classified_results,
                      spawning_actions=spawning_actions, ledger_state=state,
                      method_capabilities=caps, work_inputs={"actions": actions,
                          "dispatches": dispatch_records, "launches": launch_records,
                          "current": current_work}, **projection_options)
    return replace(prepared, task_context=context,
                   evaluation_state=context["evaluation_state"])


def project(adapter, evidence, **options) -> dict:
    """Read-only context API over the same source-owning projection builder."""
    return _project(adapter, evidence, **options)[0]


def _project(adapter, evidence, *, slots=1, control_only=False, near_miss_clusters=None, classified_results=None, spawning_actions=None, review_batch_ids=(), advisory_rows=None, ledger_state=None, method_capabilities=None, work_inputs=None, standby_slots=0, standby_requested=0, capacity=None, standby=()):
    """``standby``: ``(planning decision ID, candidate ID)`` of the controller's pending standby launches;
    a control review lists those not yet started or stopped as ``subjects.standby_launches``.
    ``near_miss_clusters``: result_id -> near-miss pool cluster (the profile's near-miss TM) of this tick
    (``ResultClusteringResult.near_miss_cluster_by_result_id``); presentation only, it orders
    the structural input rows (``trex.llm.row_priority``) and is never a snapshot row.
    ``advisory_rows``: result local_id -> that design's advisory results in the compact row form
    (``trex.observations.memory.build(rows=True)``); shown on the row as ``advisory``."""
    from ..target_context import context_for_prompt
    from ..context_profiles import configured_profile, configured_output_profile, configured_reference_profile
    adapter.archive.bind_target(adapter.target.target_id)
    context_profile = configured_profile(adapter.config)
    output_profile = configured_output_profile(adapter.config)
    reference_profile = configured_reference_profile(adapter.config)
    check_planning_work()
    from ..phase_timing import PhaseTiming
    timing = PhaseTiming()
    state = adapter.ledger.read() if ledger_state is None else ledger_state
    summary = adapter.ledger.summary(state=state)
    caps = capabilities(adapter) if method_capabilities is None else method_capabilities
    if PROTON_FAMILY not in caps:
        for key in ('ph_limits', 'ph_spent_plus_committed', 'ph_reservation_release', 'ph_lane_unavailable'):
            summary.pop(key, None)
    from ..evaluation_policy import is_default
    selected_evaluation_policy = getattr(adapter, 'evaluation_policy', None)
    if not is_default(selected_evaluation_policy):
        summary['resolved_evaluation_policy'] = adapter.evaluation_policy.document()
    entries = []
    from ..proton import blinding
    blinded = blinding.view(state)
    for result in adapter.archive.iter_records(ResultRecord, copy_records=False):
        check_planning_work()
        if result.target_id != adapter.target.target_id:
            raise ValueError('Foreign target in campaign archive')
        if blinding.withheld(blinded, result):
            continue
        row = to_jsonable(result)
        origin = (result.bins or {}).get('archive_id', adapter.origin)
        if origin != adapter.origin:
            raise ValueError('External origin requires explicit registered import')
        entries.append((RecordRef(origin, 'result', result.result_id, digest(row)), row))
    from .. import assessment_memory
    # A controller copy (SU repeat or idle fill) is not the question's own launch; it keeps no question open.
    pending_hypotheses = {hid for (bid, batch) in state['batches'].items() if not summary['batches'][bid].get('obligation_closed', False) and not controller_copy(batch) for hid in candidate_hypothesis_ids(batch.get("approved_candidate"), archive_id=adapter.origin)}
    pending_hypotheses.update((assessment_memory._request_hypothesis_id(r, archive_id=adapter.origin) for obs in state.get('advisory_observations', {}).values() if obs.get('status') in {'queued', 'running', 'held'} for r in obs.get('requests', [])))
    (latest, source_revisions) = ({}, {})
    for hypothesis in adapter.archive.iter_records(HypothesisCard, copy_records=False):
        if adapter.archive.hypothesis_matches_target(hypothesis, adapter.target.target_id):
            latest[hypothesis.hypothesis_id] = hypothesis
            source_revisions[hypothesis.hypothesis_id, digest(to_jsonable(hypothesis))] = hypothesis
    questions = []
    question_state = blinding.visible_observation_state(blinding.redacted_state(state, blinded), blinded)
    assessment_state = question_state if assessment_memory.enabled() else None
    histories = assessment_memory.history_index(latest.values(), adapter.archive.iter_records(LLMCallRecord, copy_records=False), archive_id=adapter.origin) if assessment_state is not None else {}
    recent_stateless = set([h.hypothesis_id for h in latest.values() if True][-8:])
    retained_questions = [h for h in latest.values() if True]
    if assessment_state is None:
        assessment_views = {}
    elif any((True for h in retained_questions)):
        assessment_views = assessment_memory.project_views(retained_questions, assessment_state, histories=histories)
    else:
        assessment_views = assessment_memory.project_views(retained_questions, assessment_state)
    available_refs = {digest(ref.to_dict()) for (ref, _) in entries}
    for hypothesis in retained_questions:
        pending = hypothesis.hypothesis_id in pending_hypotheses
        row = to_jsonable(hypothesis)
        ref = RecordRef(adapter.origin, 'hypothesis', hypothesis.hypothesis_id, digest(row))
        entries.append((ref, row))
        dependencies = hypothesis_comparison_refs(hypothesis)
        dependencies.extend((ref for ref in hypothesis_parent_refs(hypothesis) if ref not in dependencies))
        questions.append({'detail_ref': ref.to_dict(), 'hypothesis_id': hypothesis.hypothesis_id, **assessment_views.get(hypothesis.hypothesis_id, {}), **{'description': hypothesis.description}, 'intent': hypothesis.intent, **{'proposals': hypothesis_proposals(hypothesis), 'comparison_refs': hypothesis.comparison_refs}, **({'reference_origin': hypothesis.reference_origin} if getattr(hypothesis, 'reference_origin', None) else {}), **derived_request_completion(adapter, hypothesis, state=question_state), 'dependencies': dependencies, 'unresolved_dependencies': [r for r in dependencies if digest(r) not in available_refs], 'retention_reason': 'pending_execution' if pending else 'recent_question' if hypothesis.hypothesis_id in recent_stateless else 'archived_question', 'interpretation': 'Recorded question/interpretation, not approval, execution or experimental evidence.'})
    from ..observations import geometry as observation_geometry
    from ..observations.ingest import context_entries as observation_entries
    geometry_reviews = None
    if observation_geometry.review_required(adapter.config):
        try:
            geometry_reviews = observation_geometry.ensure_reviews(adapter, state)
        except Exception as exc:
            geometry_reviews = {'status': 'unavailable', 'reason': f'{type(exc).__name__}: {exc}'[:300]}
    visible = blinding.visible_observation_state(state, blinded)
    visible = {**visible, 'advisory_observations': {k: v for (k, v) in (visible.get('advisory_observations') or {}).items() if v.get('kind') != blinding.CALIBRATION_KIND}}
    (observation_rows, observation_view) = observation_entries(adapter, visible)
    from ..observations.automatic import summary as automatic_observation_summary
    automatic_summary = automatic_observation_summary(state, adapter.config.get('automatic_observation'))
    if automatic_summary is not None:
        observation_view['automatic_policy'] = automatic_summary
    observation_view = name_mouse_item_metrics(observation_view)
    entries.extend(observation_rows)
    (geometry_entries, geometry_by_ref) = geometry_row_bins(adapter, geometry_reviews, blinded=blinded)
    entries.extend(geometry_entries)
    paired_groups = []
    root_map = _take_root_map(adapter, evidence.tick_id)
    lane = proton_lane(adapter, blinding.redacted_state(state, blinded), root_map=root_map) if PROTON_FAMILY in caps else None
    if lane is not None:
        if lane.get('admission_receipt'):
            receipt = lane['admission_receipt']
            ref = RecordRef(adapter.origin, 'receipt', 'ph_admission:' + receipt['snapshot_id'], digest(receipt))
            entries.append((ref, receipt))
            lane['admission_detail_ref'] = ref.to_dict()
        for group in lane['paired_groups']:
            ref = RecordRef(adapter.origin, 'receipt', 'paired:' + group['comparison_group_id'], digest(group))
            entries.append((ref, group))
            paired_groups.append({**group, 'detail_ref': ref.to_dict()})
    from ..decision_memory import episodes
    from .deadline import PlanningDeadlineReached
    families = {}

    def candidate_family(candidate_id):
        if not families:
            from ..schemas import ActionCandidate
            families.update({c.candidate_id: c.method_family for c in adapter.archive.iter_records(ActionCandidate, copy_records=False)})
            families.setdefault(None, None)
        return families.get(candidate_id)
    try:
        (memory, memory_sources) = episodes(adapter.origin, blinding.redacted_state(state, blinded), summary, entries, target_profile=adapter.target_profile, evaluator=adapter.evaluator, candidate_family=candidate_family, source_hypotheses=source_revisions)
    except PlanningDeadlineReached:
        raise
    except Exception as exc:
        # One unreadable committed decision must not stop every later planning tick: this tick
        # shows no episode memory, and the fault is recorded for the operator.
        print(f"  [projection_view] decision_episode_memory unavailable: {type(exc).__name__}: {exc}", flush=True)
        try:
            adapter.archive.record_controller_error(tick_id=evidence.tick_id, phase='projection_view:decision_episode_memory', error=exc)
        except Exception:
            pass  # recording is evidence only; the tick proceeds either way
        (memory, memory_sources) = ([], [])
    entries.extend(memory_sources)
    from ..decision_memory import outcome_contexts
    (batch_decisions, observation_decisions) = outcome_contexts(visible, memory_sources)
    observation_view = {**observation_view, 'items': [{**item, 'requested_interpretation': observation_decisions.get(item['detail_ref']['local_id'].removeprefix('observation:'), [])} for item in observation_view.get('items', [])]}
    group_decisions = {}
    for (bid, conditions) in batch_decisions.items():
        contract = state['batches'].get(bid, {}).get('approved_candidate', {}).get('intent_contract', {})
        group_id = (contract.get('proton_execution') or {}).get('comparison_group_id')
        if group_id:
            group_decisions.setdefault(group_id, []).extend(conditions)
    paired_groups = [{**group, 'requested_interpretation': group_decisions.get(group['comparison_group_id'], [])} for group in paired_groups]
    from .control_actions import REJECTIONS_SHOWN, load_rejections, rejection_view, watermark_row
    rejections = {}
    for row in load_rejections(adapter, decisions=state.get('scientific_decisions')):
        rejections['decision_rejection:' + row['rejection_id']] = row
    groups = []
    for (local_id, row) in rejections.items():
        ref = RecordRef(adapter.origin, 'receipt', local_id, digest(row))
        entries.append((ref, row))
        if not groups or row.get('recorded_at') is None or groups[-1][0] != row['recorded_at']:
            groups.append((row.get('recorded_at'), []))
        groups[-1][1].append(rejection_view(ref, row))
    rejection_views = [view for (_, group) in reversed(groups) for view in group]
    from .control_actions import group_rejections
    rejection_groups = group_rejections(rejection_views)
    batch_of = row_batch_ids(state)
    modern = modern_reasoning()
    (history_summaries, history_coverage) = ({}, None)
    if modern:
        from ..context_history import ParentHistoryIndex
        from ..schemas import ActionCandidate
        cache = getattr(adapter, '_parent_history_index', None)
        if cache is None:
            cache = adapter._parent_history_index = ParentHistoryIndex()
        fallback = {}
        if any((not b.get('approved_candidate') for b in state['batches'].values())):
            fallback = {c.candidate_id: to_jsonable(c) for c in adapter.archive.iter_records(ActionCandidate, copy_records=False)}
        (history_entries, history_summaries, history_coverage) = cache.project(adapter.origin, blinding.redacted_state(state, blinded), fallback)
        entries.extend(history_entries)
    lineage_summaries = {}
    if modern and classified_results is not None:
        from ..lineage_returns import build as lineage_returns
        try:
            (lineage_entries, lineage_summaries) = lineage_returns(adapter.origin, entries, root_map[0], classified_results, spawning_actions or {}, blinding.redacted_state(state, blinded), su_status=evidence.foldseek_su_status)
            entries.extend(lineage_entries)
            history_coverage = {**history_coverage, 'lineage_returns_status': 'available' if lineage_entries else 'unavailable'}
        except Exception as exc:
            history_coverage = {**history_coverage, 'lineage_returns_status': 'unavailable', 'lineage_returns_error': f'{type(exc).__name__}: {exc}'[:240]}
    from ..execution_examples import build as execution_examples
    from ..schemas import ActionCandidate, DispatchRecord, LaunchDecision
    from ..evidence.attribution import index_actions_by_spawned_result
    from ..work_records import captured_from_evidence, merge as merge_work_records
    from ..tick.archive_snapshot import build_work_records
    from dataclasses import replace
    if work_inputs is None:
        work_inputs = {"actions": list(adapter.archive.iter_records(ActionCandidate, copy_records=False)),
                       "dispatches": list(adapter.archive.iter_records(DispatchRecord, copy_records=False)),
                       "launches": list(adapter.archive.iter_records(LaunchDecision, copy_records=False)),
                       "current": captured_from_evidence(evidence)}
    raw_results = [ResultRecord(**row) for ref, row in entries if ref.kind == "result"]
    work_spawning = (index_actions_by_spawned_result(work_inputs["actions"], raw_results)
                     if spawning_actions is None else spawning_actions)
    example_entries, example_view = execution_examples(adapter.origin, entries, classified_results,
        work_spawning, counts=adapter.config.get("execution_example_counts"), su_status=evidence.foldseek_su_status)
    current_records = build_work_records(work_inputs["actions"], work_inputs["dispatches"],
        work_inputs["launches"], current_work=work_inputs["current"], selected_candidate_ids=[],
        interrupted_candidate_ids={parent for result in classified_results or ()
            if result.exit_status == "interrupted" for parent in result.parent_ids})
    merged_work = merge_work_records(current_records, example_view, example_entries, entries,
        work_inputs["actions"], work_inputs["dispatches"], work_inputs["launches"], work_spawning,
        origin=adapter.origin, counts=adapter.config.get("execution_example_counts"))
    # Reuse existing selected parents/results; no independent diagnostic population.
    from ..target_diagnostics import observation as goal_observation
    result_sources = {digest(ref.to_dict()): (ref, row) for ref, row in entries if ref.kind == 'result'}
    goal_views = {}
    def goal_for(source_ref):
        key = digest(source_ref)
        if key not in goal_views:
            original = result_sources.get(key)
            captured = (goal_observation(ResultRecord(**original[1]), source_ref,
                        os.environ.get('TREX_TARGET_DIAGNOSTICS_DIR')) if original else None)
            goal_views[key] = captured[2] if captured else None
            if captured:
                entries.append((captured[0], captured[1]))
        return goal_views[key]
    goal_parent_refs = set()
    for parent in merged_work["parents"].values():
        lineage = lineage_summaries.get(parent["ref"]["local_id"])
        if parent["status"] == "recorded" and lineage:
            parent["lineage_return_ref"] = lineage["detail_ref"]
        if parent['status'] == 'recorded':
            observation = goal_for(parent['ref'])
            if observation is not None:
                parent.setdefault('advisory', []).append(observation)
                goal_parent_refs.add(digest(parent['ref']))
    from ..methods.evidence import bind_failure_refs
    evidence = replace(evidence, execution_realization={**(evidence.execution_realization or {}),
                                                       "work_records": merged_work},
                       independent_evaluations=bind_failure_refs(evidence.independent_evaluations, entries))
    base_evidence = to_jsonable(evidence)
    base_evidence.pop("task_context", None)
    for key in EVIDENCE_CONTROLLER_ONLY_FIELDS:
        base_evidence.pop(key, None)
    base_evidence["evaluation_state"] = summary
    evidence_ref = RecordRef(adapter.origin, "evidence", evidence.tick_id, digest(base_evidence))
    entries.insert(0, (evidence_ref, base_evidence))
    entries.extend(example_entries)
    from ..evidence.route_ledger import result_route_source, route_id_for_source
    by_result_id = {r.result_id: r for r in raw_results}
    route_links = {}
    for ref, row in entries:
        if ref.kind != "result":
            continue
        record = ResultRecord(**row)
        source = result_route_source(record, by_result_id, work_spawning)
        if source is not None:
            route_links[digest(ref.to_dict())] = route_id_for_source(source, evidence.route_ledger)
    indexes = context_index_entries(adapter.origin, entries, batch_of, memory, paired_groups, questions, plans=[p for p in lane['plans'] if p.get('reservation_status') == 'available'] if modern and lane is not None else None, history_summaries=history_summaries if modern else None, route_links=route_links)
    entries.extend(indexes.values())
    priors = context_for_prompt(evidence.target_id)
    static_refs = {}
    static_rows = [('reviewed_priors', priors), ('method_cards', {'schema': 'trex.method-card-view', 'goal_profile': campaign_contract.goal_profile(), 'cards': campaign_contract.method_cards(caps)})]
    if modern:
        static_rows.append(('capability_notes', capability_notes_row(caps)))
    for (name, row) in static_rows:
        if isinstance(row, dict):
            ref = RecordRef(adapter.origin, 'receipt', f'{name}:{digest(row)}', digest(row))
            entries.append((ref, row))
            static_refs[name] = ref.to_dict()
    watermark = watermark_row(state)
    watermark_ref = RecordRef(adapter.origin, 'receipt', f"ledger_subjects:{state['revision']}", digest(watermark))
    entries.append((watermark_ref, watermark))
    check_planning_work()
    snapshot_id = validated_snapshot_id(entries)
    directory = adapter.archive.root / 'evidence_snapshots'
    directory.mkdir(exist_ok=True)
    (parents, proton_plans) = ([], [])
    if lane is not None:
        if PROTON_FAMILY not in caps:
            lane['reasons'].append('no_method_qualification_receipt_configured')
        elif not caps[PROTON_FAMILY]['executable']:
            lane['reasons'].append(caps[PROTON_FAMILY].get('unavailable_reason') or 'capability_not_executable')
        parents = lane['parents']
        proton_plans = [p for p in lane['plans'] if p['reservation_status'] == 'available']
        if PROTON_FAMILY in caps:
            cap = caps[PROTON_FAMILY]
            cap['native_parameters'] = {**cap['native_parameters'], 'center_plan_id': {'enum': [p['center_plan_id'] for p in proton_plans]}}
            if cap['executable'] and lane['status'] != 'available':
                cap.update(executable=False, availability='unavailable', unavailable_reason='; '.join(lane['reasons']), unavailable_class='recoverable')
            elif cap['executable'] and (not proton_plans):
                cap.update(executable=False, unavailable_reason='no_registered_unreserved_center_plan')
    cards = campaign_contract.method_cards(caps)
    input_rows = [{'ref': ref.to_dict(), 'citation_key': ref.key, **({'route_id': route_links[digest(ref.to_dict())]} if digest(ref.to_dict()) in route_links else {}), 'metrics': row.get('metrics', {}), 'bins': row.get('bins', {}), 'family': row.get('method_family'), 'artifacts': row.get('artifacts', {})} for (ref, row) in entries if ref.kind == 'result']
    from ..structural_progress import progress
    ph_by_ref = {}
    if lane is not None and lane.get('admission_receipt'):
        ph_by_ref = {digest(e['canonical_evaluation_ref']): e for e in lane['admission_receipt']['entries'] if e.get('canonical_evaluation_ref')}
    lengths = row_binder_lengths(blinding.redacted_state(state, blinded)) if modern else {}
    family_of_result = {row.get('result_id'): row.get('method_family') for (ref, row) in entries if ref.kind == 'result'}
    for row in input_rows:
        if modern:
            from ..context_history import summary_for
            row['execution_history'] = summary_for(row['ref'], history_summaries)
            if row['ref']['local_id'] in lineage_summaries:
                row['lineage_returns'] = lineage_summaries[row['ref']['local_id']]
        row['structural_progress'] = progress(row)
        row.update(parent_geometry(adapter, {'artifacts': row['artifacts'], 'method_family': row['family']}))
        key = digest(row['ref'])
        row['batch_id'] = batch_of.get(key)
        if row['batch_id'] in batch_decisions:
            row['requested_interpretation'] = batch_decisions[row['batch_id']]
        if key in lengths:
            row['bins'] = {**row['bins'], 'binder_length': lengths[key]}
        if key in geometry_by_ref:
            row['bins'] = {**row['bins'], **geometry_by_ref[key]['bins']}
            row['geometry_ref'] = geometry_by_ref[key]['ref']
        if modern and root_map[0] is not None:
            origin = root_map[0].origin_of(row['ref'])
            if origin is not None:
                row['bins'] = {**row['bins'], 'root_generator_family': family_of_result.get(origin), 'root_cluster_id': root_map[0].cluster_of(row['ref'])}
        cluster = (near_miss_clusters or {}).get(row['ref']['local_id'])
        if cluster:
            row['near_miss_cluster'] = cluster
        if row['ref']['local_id'] in (advisory_rows or {}):
            row['advisory'] = advisory_rows[row['ref']['local_id']]
        if key in ph_by_ref:
            entry = ph_by_ref[key]
            reasons = [*(entry.get('admission') or {}).get('reasons', []), *entry.get('details', [])]
            if entry.get('status') == 'ineligible':
                from ..proton.admission import decisive_first
                reasons = decisive_first(reasons)
            row['ph_admission'] = {'tier': entry.get('tier'), 'status': entry.get('status'), **({'geometry_review_status': entry['geometry']['status']} if entry.get('geometry') else {}), 'reasons': reasons[:4], 'reasons_total': len(reasons), 'source': 'parent_supply.admission_detail_ref'}
    strict_by_batch = {}
    for row in input_rows:
        if row.get('batch_id') and (row.get('bins') or {}).get('canonical_evaluation_class') == 'strict':
            strict_by_batch[row['batch_id']] = strict_by_batch.get(row['batch_id'], 0) + 1
    for capsule in memory:
        capsule['batch_coverage'] = {bid: {**counts, 'strict_canonical_evaluation_visible': strict_by_batch.get(bid, 0), 'native_charged_GPU_h': state['batches'][bid]['charged_gpu_h']} for (bid, counts) in capsule['batch_coverage'].items()}
    ph_p1 = ph_p1_qualification_view(adapter, state, lane) if modern and lane is not None else None
    from ..proton.parent_policy import configured as proton_parent_criteria
    from ..qualification.policy import required as qualification_required
    ph_state = {'ph_p1_qualification': ph_p1, 'parent_criteria': proton_parent_criteria(adapter.config), 'qualification_required': qualification_required(adapter.config), 'lane_executable': bool((caps.get(PROTON_FAMILY) or {}).get('executable')), 'lane_reason': (caps.get(PROTON_FAMILY) or {}).get('unavailable_reason') if PROTON_FAMILY in caps else 'no_method_qualification_receipt_configured'} if PROTON_FAMILY in caps else None
    spec = campaign_contract.specification(ph_state=ph_state, policy=selected_evaluation_policy, geometry_review_required=observation_geometry.review_required(adapter.config))
    from .tranche_controller import context_budget_kb
    context = {'profile': campaign_contract.goal_profile(), 'card_profile': campaign_contract.CARD_PROFILE, 'context_budget_kb': context_budget_kb(adapter.config), 'archive_id': adapter.origin, 'snapshot_id': snapshot_id, 'ledger_revision': state['revision'], 'ledger_sha256': digest(state), 'target': adapter.target_profile, 'reviewed_priors': priors, 'generation_conditioning': {'target_constraint': to_jsonable(adapter.target), 'target_constraint_sha256': digest(to_jsonable(adapter.target)), 'meaning': 'Actual frozen generator conditioning. A historical target_id label is not a hotspot identifier.'}, 'goal': spec['campaign_goal'], 'success_hierarchy': spec['success_hierarchy'], 'method_cards': cards, 'method_cards_sha256': digest(cards), 'capabilities': caps, 'capability_snapshot_sha256': digest(caps), 'observation_protocols': observation_protocol_view(adapter), 'advisory_observations': observation_view, **({'geometry_reviews': geometry_reviews} if geometry_reviews is not None else {}), 'summary_ref': evidence_ref.to_dict(), 'input_rows': input_rows, 'active_question_memory': questions, 'decision_episode_memory': memory, 'previous_rejections': rejection_groups[:REJECTIONS_SHOWN], 'previous_rejections_coverage': {'shown': min(REJECTIONS_SHOWN, len(rejection_groups)), 'total': len(rejection_groups), 'omitted': max(0, len(rejection_groups) - REJECTIONS_SHOWN), 'receipts_total': len(rejection_views), 'order': 'newest_first', 'grouping': 'one item per distinct correction, with its latest receipt and occurrence count', 'meaning': 'Rejected proposals, not failed proteins or executed experiments. Historical reasons do not replace current resources.'}, 'subject_watermark': {'ledger_revision': state['revision'], 'ref': watermark_ref.to_dict()}, 'detail_refs': [ref.to_dict() for (ref, _) in entries], 'context_indexes': {name: ref.to_dict() for (name, (ref, _)) in indexes.items()}, 'static_context_refs': static_refs, 'input_row_coverage': {'shown': len(input_rows), 'total': len(input_rows)}, 'evaluation_state': summary, 'parent_supply': {'PH_admissible_parent_count': None, 'PH_admissible_distinct_roots': None, 'pilot_coverage_shortfall': None, 'status': 'eligibility_panel_not_yet_qualified', 'near_miss_axis_deficits': to_jsonable(evidence.axis_stats), 'cost_denominator': {'spent_worker_GPU_h': state['spent_gpu_h'], 'basis': 'worker GPU-h the tranche ledger has charged so far: settled work plus the incremental charges of running workers, so it already includes part of the in-flight GPU-h (natives, canonical L, observations, pH calibration, evaluator canaries); CPU-only work outside the worker pool is CPU core-h only; not the SU objective denominator (campaign worker-wall GPU-h)', 'cpu_core_h_outside_worker_pool': sum((x.get('cpu_core_h', 0.0) for x in state.get('ph_auxiliary_costs', {}).values() if x.get('status') == 'charged' and x.get('reservation_basis', x.get('basis')) == 'cpu_core_h_outside_worker_pool'))}}}
    if not is_default(selected_evaluation_policy):
        context['resolved_evaluation_policy'] = adapter.evaluation_policy.document()
    budget_path = adapter.archive.root / 'provider_budget.json'
    if budget_path.exists():
        from .provider_budget import ProviderBudget
        provider_state = json.loads(budget_path.read_text())
        monetary = ProviderBudget._cost_state(provider_state)
        unresolved = monetary['unresolved_attempts']
        if monetary['max_cost_usd'] is None:
            unresolved = [token for token in unresolved if provider_state['attempts'][token]['status'] == 'reserved']
        context['llm_budget'] = {**{k: monetary[k] for k in ('max_cost_usd', 'reported_cost_usd', 'remaining_cost_usd', 'admission_blocked')}, 'unresolved_attempt_count': len(unresolved), 'remaining_attempts': max(0, provider_state['limits']['max_attempts'] - len(provider_state['attempts'])), 'scope': 'At context snapshot creation; reported API-equivalent estimate, not invoice. Live admission may have less remaining. Unknown cost blocks new paid calls when a monetary cap exists.'}
    if modern:
        context['parent_history_coverage'] = history_coverage
        context['context_efficiency_profile'] = context_profile
        context['output_profile'] = output_profile
        if reference_profile != 'full_refs':
            context['reference_profile'] = reference_profile
    if lane is not None:
        context['proton_plans'] = proton_plans
    if lane is not None:
        admitted = [p for p in parents if p['admission']['status'] == 'admissible']
        roots = {p['root_cluster'] for p in admitted if p['root_cluster'] is not None}
        supply = lane['supply'] or {}
        measured = (supply.get('PH_admissible_parents') or {}).get('status') == 'measured'
        root_supply = supply.get('PH_admissible_distinct_roots') or {}
        context['parent_supply'].update(PH_admissible_parent_count=supply['PH_admissible_parents']['value'] if measured else None, PH_admissible_parent_count_source='canonical_L_admission_supply_summary' if measured else 'unknown: canonical-L admission not assessed (' + ('; '.join(lane['reasons']) or 'no admission receipt')[:200] + ')', PH_admissible_distinct_roots=root_supply.get('value') if measured and root_supply.get('status') == 'measured' else None, registered_admissible_parent_count=len(admitted), status='campaign_canonical_L_auto_admission' if lane['admission_snapshot_id'] else 'registered_parent_coverage_only', registry_total=len(parents), known_root_clusters=len(roots), unclustered_parents=sum((p['root_cluster'] is None for p in admitted)), pilot_coverage_shortfall=supply.get('pilot_coverage_shortfall'), pilot_budget=lane.get('pilot_budget'), supply_summary=supply, admission_snapshot_id=lane['admission_snapshot_id'], admission_detail_ref=lane.get('admission_detail_ref'), admission_counts=lane.get('admission_counts'), admissions=lane.get('admissions', []), lane_status=lane['status'], lane_reasons=lane['reasons'], unavailable_registry_items=lane['unavailable_items'], roots_status=lane['roots_status'], retired_center_plans=lane.get('retired_plans', []), stage_A_preparation=lane.get('stage_A_preparation'), parents=[{'ref': p['local_ref'], 'admission': p['admission'], 'root_cluster': p['root_cluster'], 'geometry': (p.get('full_ecd_geometry') or {}).get('status')} for p in parents])
        context['paired_proton_groups'] = paired_groups
        context['ph_tau'] = ph_tau_view(adapter, state, paired_groups)
        if ph_p1 is not None:
            context['parent_supply']['ph_p1_qualification'] = ph_p1
    if modern:
        context['utilization'] = utilization_view(adapter)
    from .control_actions import action_schema, llm_campaign_stop_allowed
    context['action_schema'] = {**action_schema(adapter.config), **observation_action_schema(context['observation_protocols'], adapter.config)}
    if adapter.config['mode'] == 'adaptive_qualification':
        context['qualification_task'] = adapter.config['campaign'].get('qualification_task')
    context['dispatch_slots'] = slots
    current_work = work_inputs['current'] or {}
    if 'idle_worker_gpus' in current_work:
        context['idle_worker_gpus'] = current_work['idle_worker_gpus']
    context['current_time_unix'] = time.time()
    from .active_work import project as active_work_view
    from ..schemas import DispatchRecord
    work_view = active_work_view(state['batches'], (to_jsonable(row) for row in adapter.archive.iter_records(DispatchRecord, copy_records=False)), review_batch_ids=review_batch_ids, now=context['current_time_unix'], allocation_deadline=float(os.environ.get('TREX_ALLOCATION_DEADLINE_EPOCH', 'inf')))
    if work_view['items']:
        review_comparison(adapter, evidence, state, work_view, context.get('capabilities') or {})
        context['active_work'] = work_view
    context['allocation_remaining_wall_s'] = max(0, evidence.remaining_wall_h * 3600)
    context['review_scope'] = 'existing_work_control_only' if control_only else 'drained_tranche_planning'
    from . import control_actions
    if control_only:
        if control_actions._a5x():
            context['action_schema'] = {**context['action_schema'], 'action_enum': control_actions.control_review_action_enum(), 'scope': 'Existing subjects only; no candidate launch.'}
        else:
            context['action_schema'] = {**action_schema(adapter.config), 'action_enum': control_actions.control_review_action_enum(), 'scope': 'Existing subjects only; no candidate launch or evaluation admission.'}
    context['decision_instruction'] = decision_instruction(standby_slots)
    if standby_slots > 0 and not control_only:
        # Per tick, so outside the static instruction: workers expected to free mid-decision.
        context['standby_requested'] = max(0, min(int(standby_requested), int(standby_slots)))
        if capacity is not None:
            # The controller's own records (trex.execution.capacity); never estimated here.
            context['capacity_until_next_decision'] = dict(capacity)
    context['subjects'] ={**({'campaign': {'archive_id': adapter.origin, 'kind': 'campaign', 'local_id': adapter.target.target_id}} if llm_campaign_stop_allowed() else {}), 'batches': [{'archive_id': adapter.origin, 'kind': 'batch', 'local_id': k} for k in state['batches']]}
    # Both a control-only and a folded review may STOP a queued candidate.
    stopped = {stop['candidate_id'] for stop in state.get('standby_stops', {}).values()}
    origins = {cid: did for did, cid in standby if cid not in state['batches'] and cid not in stopped}
    if origins and control_actions._a5x():
        context['subjects']['standby_launches'] = [
            {'archive_id': adapter.origin, 'kind': 'candidate', 'local_id': cid} for cid in origins]
        if len(set(origins.values())) == 1:
            context['subjects']['standby_decision_id'] = next(iter(origins.values()))
        else:
            context['subjects']['standby_decision_ids'] = origins
    context['leases'] = {bid: {k: batch.get(k) for k in ('cap_gpu_h', 'charged_gpu_h', 'cap_wall_h', 'native_resource', 'native_cpu_threads', 'cpu_cap_core_h', 'charged_cpu_core_h', 'lease_expires_at', 'next_review_after_s', 'lease_revision', 'stop_requested', 'dispatch_state')} for (bid, batch) in state['batches'].items()}
    if PROTON_FAMILY in caps:
        from .cpu_workers import native_cpu_threads
        context['native_cpu_execution'] = {'threads': native_cpu_threads(), 'gpu_slots_used': 0, 'method': 'proton_pottsmpnn_redesign', 'resource_increment_semantics': 'For CPU Proton only, resource_increment.gpu_h is the compatibility field name for native wall-hours; reserve/charge CPU threads x wall-hours and zero native GPU-h. AF2 evaluations reserve and use GPUs separately.'}
    # Freeze observations before the one final snapshot write. The provisional
    # context only reuses the existing result selection; it is never published.
    from ..decision_context import prompt_view
    context['context_sha256'] = digest(context)
    selected = {digest(row['ref']) for row in prompt_view(context)['input_rows']}
    for row in input_rows:
        key = digest(row['ref'])
        if key in selected and key not in goal_parent_refs:
            observation = goal_for(row['ref'])
            if observation is not None:
                row.setdefault('advisory', []).append(observation)
    context.pop('context_sha256')
    timing.mark('context_assembly')
    snapshot_id = validated_snapshot_id(entries)
    context['snapshot_id'] = snapshot_id
    context['detail_refs'] = [ref.to_dict() for ref, _ in entries]
    path = directory / f'{snapshot_id}.json'
    payload = {'schema': 'trex.evidence-snapshot', 'snapshot_id': snapshot_id, 'entries': [{'ref': ref.to_dict(), 'row': row} for (ref, row) in entries]}
    timing.mark('snapshot_assembly')
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded != payload:
            raise ValueError('Immutable snapshot changed')
    if not path.exists():
        atomic_json(path, payload)
    timing.mark('snapshot_io')
    from ..decision_memory import previous_context, supply_signals
    previous = previous_context(adapter, evidence)
    if (previous and previous.get("archive_id") == context["archive_id"]
            and previous.get("summary_ref") != context["summary_ref"]):
        from .control_actions import focus_repeated_rejections
        context["previous_rejections"] = focus_repeated_rejections(
            context["previous_rejections"], previous.get("previous_rejections") or [])
    context['supply_signals'] = supply_signals(adapter, evidence, context, roots=root_map[0], root_error=root_map[1], previous=previous)
    context['decision_focus'] = decision_focus(adapter, evidence, context, previous=previous, scan=False)
    if PROTON_FAMILY not in caps:
        for key in ('PH_admissible_parent_count', 'PH_admissible_distinct_roots',
                    'pilot_coverage_shortfall', 'status'):
            context['parent_supply'].pop(key, None)
        context['parent_supply']['cost_denominator']['basis'] = context['parent_supply']['cost_denominator']['basis'].replace('pH calibration', 'auxiliary work')
        for key in ('ph_limits', 'ph_spent_plus_committed'):
            context['decision_focus']['resources'].pop(key, None)
    context['context_sha256'] = digest(context)
    if modern and context_profile != 'legacy':
        timing.mark('context_finalization')
        audit = {'schema': 'context_processing_v1', 'snapshot_id': snapshot_id, 'context_sha256': context['context_sha256'], 'ledger_revision': state['revision'], 'projection_elapsed_s': sum(timing.durations.values()), 'projection_timing': timing.document(), 'snapshot_bytes': path.stat().st_size, 'input_rows': len(input_rows), 'history': getattr(getattr(adapter, '_parent_history_index', None), 'last_audit', None)}
        audit_dir = adapter.archive.root / 'context_processing'
        audit_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(audit_dir / f"{context['context_sha256']}.json", audit)
    check_planning_work()
    return context, evidence


def row_batch_ids(state) -> dict:
    """digest(result ref) -> subject batch ID for native finals and their L receipts."""
    out = {}
    for bid, batch in state["batches"].items():
        for row in batch.get("final_rows", []):
            if row.get("source_ref"):
                out[digest(row["source_ref"])] = bid
    for obligation in state["obligations"].values():
        if obligation.get("receipt_ref") and obligation.get("batch_id"):
            out[digest(obligation["receipt_ref"])] = obligation["batch_id"]
    return out


def _frozen_binder_length(frozen):
    if not isinstance(frozen, dict):
        return None
    identity, chain_map = frozen.get("identity") or {}, frozen.get("chain_map") or {}
    sequence = (identity.get("chain_sequences") or {}).get(chain_map.get("binder_chain"))
    return len(sequence) if isinstance(sequence, str) and sequence else None


def row_binder_lengths(state) -> dict:
    """digest(result ref) -> verified binder length of the frozen design input, for native
    finals (source_ref) and their canonical L receipts (receipt_ref of the same final row)."""
    out = {}
    for batch in state["batches"].values():
        for row in batch.get("final_rows", []):
            length = _frozen_binder_length(row.get("frozen_input"))
            if row.get("source_ref") and length is not None:
                out[digest(row["source_ref"])] = length
    for obligation in state["obligations"].values():
        source = obligation.get("source_ref")
        if obligation.get("receipt_ref") and source and digest(source) in out:
            out[digest(obligation["receipt_ref"])] = out[digest(source)]
    return out


def capability_notes_row(caps) -> dict:
    """Full receipt notes and omitted-parameter defaults per method (the packed core shows
    fixed-size summaries and points here)."""
    families = {}
    for family, cap in sorted(caps.items()):
        notes = {k: cap[k] for k in ("omitted_parameter_defaults", "runtime_evidence", "limitations",
                                     "refinement_cost_model")
                 if isinstance(cap, dict) and k in cap}
        if notes:
            families[family] = notes
    return {"schema": "trex.capability-notes.v1", "families": families,
            "meaning": ("Receipt runtime evidence/limitations and what omitting a native parameter means, "
                        "as verified for this snapshot. Not qualification or performance evidence.")}


def ph_p1_qualification_view(adapter, state, lane) -> dict:
    """The configured PH-P1 scope/control receipt (status, control pass counts,
    limitations), so PH-P1 parents can be weighed against PH-P0 parents."""
    receipt = (lane or {}).get("admission_receipt") or {}
    value = receipt.get("qualification")
    if value == {} or (value is None and receipt.get('schema') == 'trex.ph-admission-snapshot.v2'
                       and receipt.get('entries') == []):
        return {'status':'not_required', 'applies_to':'Recorded PH-P1 evidence only; current parent_criteria governs admission'}
    if value is None:
        try:
            from ..proton.registry import CampaignView, _qualification
            value = _qualification(CampaignView.from_adapter(adapter, state))
        except Exception as exc:  # noqa: BLE001 - lane evidence only; never halts planning
            return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    if not isinstance(value, dict):
        return {"status": "unavailable", "reason": "no qualification state"}
    summary = value.get("summary") or {}
    out = {"status": value.get("status"), "receipt_id": value.get("receipt_id"),
           "positive_controls": summary.get("positive_controls"),
           "positive_controls_PH_P1_numeric_pass": summary.get("positive_controls_PH_P1_numeric_pass"),
           "limitations": [str(x) for x in (value.get("limitations") or [])],
           "not_evidence_of": value.get("not_evidence_of"),
           "applies_to": ("parents admitted at tier PH-P1 (parent_supply.admissions tier); PH-P0 parents rest on "
                          "strict canonical L and do not depend on this receipt"),
           "source": "parent_supply.admission_detail_ref (field qualification)"}
    if value.get("reason"):
        out["reason"] = str(value["reason"])[:200]
    return {k: v for k, v in out.items() if v is not None}


def utilization_view(adapter) -> dict:
    """Cumulative observed GPU allocation, busy fraction and idle GPU-h by exclusive cause
    (scheduler_observations.json totals; no per-design or L values)."""
    from .scheduler_accounting import IDLE_CAUSES
    path = Path(adapter.archive.root) / "scheduler_observations.json"
    scope = ("controller-observed worker GPU allocation (sampled segments); each idle interval has one cause; "
             "committed_tranche_barrier = free GPUs held by a safety condition (a launch running "
             "on another worker, its open round or its L never holds planning)")
    if not path.is_file():
        return {"status": "unobserved", "scope": scope}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:200], "scope": scope}
    allocated = data.get("allocated_observed_gpu_h")
    idle = {k: v for k, v in (data.get("idle_by_cause_gpu_h") or {}).items()
            if k in IDLE_CAUSES and isinstance(v, (int, float))}
    busy = (allocated - sum(idle.values())) / allocated if isinstance(allocated, (int, float)) and allocated > 0 else None
    return {"status": "measured", "allocated_observed_gpu_h": allocated, "busy_fraction": busy,
            "idle_gpu_h_by_cause": idle, "scope": scope}


#: ``task_context.decision_instruction``: what this call must return.
#:
#: Planning can start while every worker is still busy, so one of these launches may
#: be a lookahead that starts when the next worker frees. The count is exactly what the
#: controller will accept and dispatch; the wait is stated rather than hidden, because a
#: decision whose evidence is time-critical should know it may not start at once.
DECISION_INSTRUCTION = (
    "Launch at most dispatch_slots new candidates: each launch needs a ranked "
    "candidate decision AND a continue action with its resource_increment. Ranked "
    "options without continue are ranked only, never launched. Control/observation "
    "actions may have no candidate decisions. dispatch_slots is how many launches the "
    "controller will accept now; when every worker is busy it is one lookahead launch "
    "that starts as soon as the next worker frees. idle_worker_gpus counts free worker GPUs at "
    "the snapshot. When several can run worthwhile independent jobs, give each its own continue "
    "and affordable lease in this response. You may leave capacity free to await evidence."
)

# Structural planning decisions can leave funded candidates available across ticks.
RANKED_DECISION_INSTRUCTION = (
    "Launch at most dispatch_slots new candidates immediately. Give each immediate launch its own "
    "ranked candidate decision and explicit continue with resource_increment. For a lower-priority "
    "GPU candidate you would allow on a vacant worker, place its own startup_grant on that "
    "candidate_decision using the same three resource_increment fields. Ranking alone grants no "
    "resources. Deferred continues precede independently funded rankings. Funded work stays "
    "available across decisions until started, stopped, or ineligible. The controller rechecks "
    "the budget and deadline at admission. To withdraw pending work, stop its listed candidate. "
    "Review a started batch with the ordinary batch controls. You may leave candidates unfunded."
)
STANDBY_INSTRUCTION = (
    " Standby capacity estimates up to {n} additional GPU workers. task_context.standby_requested "
    "is the expected number free when this decision arrives. Approved work that leaves capacity unused "
    "before the next decision leaves GPUs idle; prefer filling task_context.capacity_until_next_decision "
    "with launches worth running (more or larger launches within the contract ranges and budget). "
    "You may approve none."
)
BUDGET_BACKUP_INSTRUCTION = (
    " If a higher-ranked continue is refused for budget, the next continued candidate in global_rank "
    "order takes its slot; you may continue lower-ranked candidates beyond dispatch_slots as budget backups."
)


def decision_instruction(standby_slots: int = 0) -> str:
    """Describe the current profile's immediate and deferred launch authority."""
    from .. import decision_rule_profiles
    if not decision_rule_profiles.a5x_decision_rules():
        return DECISION_INSTRUCTION
    if standby_slots <= 0:
        return RANKED_DECISION_INSTRUCTION + BUDGET_BACKUP_INSTRUCTION
    return RANKED_DECISION_INSTRUCTION + STANDBY_INSTRUCTION.format(n=int(standby_slots))


PLANNER_STANDBY_INSTRUCTION = (
    "Besides the immediate dispatch_slots wave, propose independent options worth running on a "
    "vacant worker using current evidence. At most four cards still applies. Funded options remain "
    "available across decisions. task_context.standby_requested estimates near-term spare capacity "
    "among up to {n} additional GPU workers. Approved work that leaves capacity unused before the next "
    "decision leaves GPUs idle; prefer options that fill task_context.capacity_until_next_decision with "
    "launches worth running (more or larger launches within the contract ranges and budget). Leave standby "
    "empty if the next experiment needs pending results."
)


def standby_slots_offered(instruction) -> int:
    """Return the capacity forecast in an exact structural planning instruction."""
    import re
    if not isinstance(instruction, str) or not instruction.startswith(RANKED_DECISION_INSTRUCTION):
        return 0
    match = re.search(r"up to (\d+) additional GPU workers", instruction)
    count = int(match.group(1)) if match else 0
    return count if count > 0 and decision_instruction(count) == instruction else 0


def planner_decision_instruction(instruction) -> str | None:
    """Show the Planner's capacity forecast when one is available."""
    count = standby_slots_offered(instruction)
    return PLANNER_STANDBY_INSTRUCTION.format(n=count) if count else None


def geometry_row_bins(adapter, geometry_reviews, *, blinded=None):
    """Bounded per-row geometry bins plus the receipt as a citable snapshot row.

    Only receipts of the current flag/rule profile are used. Values are copied
    from the receipt's canonical L prediction flags (and the design input's
    configured-cleft flag); a missing flag stays None. These are review proxies,
    never binding, pose-support or pH evidence. A receipt of a
    blinded lambda>0 L prediction (``blinding.view``) is never a snapshot row
    while blinded (child geometry is a withheld L-derived field).
    """
    from ..observations import geometry as observation_geometry
    if not isinstance(geometry_reviews, dict) or geometry_reviews.get("status") != "measured":
        return [], {}
    rule = geometry_reviews.get("rule_profile")
    entries, by_ref = [], {}
    try:
        receipts = observation_geometry.load_receipts(adapter.archive.root)
    except (OSError, ValueError):  # flags are evidence, never a planning blocker
        return [], {}
    withheld = (blinded or {}).get("obligations") or set()
    for item in receipts:
        body = item["body"]
        l_ref = body.get("canonical_evaluation_result_ref")
        if not isinstance(l_ref, dict) or (body.get("rule_profile") or {}).get("id") != rule:
            continue
        if body.get("obligation_id") in withheld:
            continue
        flags = body.get("flags") or {}
        predicted, design = flags.get("canonical_L_prediction") or {}, flags.get("frozen_design_input") or {}
        definition = body.get("flags_definition") or {}
        totals = predicted.get("trimer_overlap_totals") or {}
        contacted = predicted.get("protomers_contacted")
        ref = RecordRef(adapter.origin, "receipt",
                        f"geometry:{body.get('obligation_id')}:{rule or 'flags_only'}", digest(body))
        entries.append((ref, body))
        by_ref[digest(l_ref)] = {"ref": ref.to_dict(), "bins": {
            "geometry_status": body.get("status"),
            "geometry_scope": "canonical_L_prediction",
            "geometry_configured_cleft_engaged": predicted.get("configured_cleft_engaged"),
            "geometry_occupied_cleft_index": predicted.get("occupied_cleft_index"),
            "geometry_protomers_contacted": ",".join(contacted) if isinstance(contacted, list) else None,
            "geometry_overlap_pairs_below_severe": totals.get(
                f"heavy_atom_pairs_below_{definition.get('overlap_severe_proxy_A')}A"),
            "geometry_design_configured_cleft_engaged": design.get("configured_cleft_engaged")}}
    return entries, by_ref


INDEX_SCHEMA = "trex.context-index.v1"


def context_index_entries(origin, entries, batch_of, memory, paired_groups, questions, plans=None,
                          history_summaries=None, route_links=None) -> dict:
    """One immutable, pageable index row per bounded prompt collection.

    The prompt shows capped collections; these rows list every member in a fixed
    order with its exact typed ref so any omitted item stays reachable through
    ``needs_context_pages`` (field ``items``) and then ``needs_context_refs``.
    """
    def index(name, items, order):
        row = {"schema": INDEX_SCHEMA, "collection": name, "order": order, "total": len(items), "items": items,
               "meaning": "Complete presentation index of this snapshot; not a ranking or a failure list."}
        return RecordRef(origin, "receipt", "index:" + name, digest(row)), row
    rows = []
    for ref, row in entries:
        if ref.kind != "result":
            continue
        bins = row.get("bins") or {}
        rows.append({"ref": ref.to_dict(), "family": row.get("method_family"),
                     "batch_id": batch_of.get(digest(ref.to_dict())),
                     **({"route_id": route_links[digest(ref.to_dict())]}
                        if route_links is not None and digest(ref.to_dict()) in route_links else {}),
                     "observation_profile": bins.get("observation_profile"),
                     "evaluation_status": bins.get("evaluation_status"), "canonical_evaluation_class": bins.get("canonical_evaluation_class")})
        if history_summaries is not None:
            from ..context_history import summary_for
            rows[-1]["execution_history"] = summary_for(ref.to_dict(), history_summaries)
    out = {"input_rows": index("input_rows", rows, "archive_order"),
           "decision_episodes": index("decision_episodes", [
               {"decision_id": c["decision_id"], "detail_ref": c["detail_ref"], "status": c["status"],
                "families": c["families"], "has_execution_or_measurement_failure":
                c["has_execution_or_measurement_failure"]} for c in memory], "commit_order"),
           "active_questions": index("active_questions", [
               {"hypothesis_id": q["hypothesis_id"], "detail_ref": q["detail_ref"], "intent": q["intent"],
                "retention_reason": q["retention_reason"]} for q in questions], "archive_order")}
    if paired_groups:
        out["paired_proton_groups"] = index("paired_proton_groups", [
            {"comparison_group_id": g["comparison_group_id"], "detail_ref": g["detail_ref"],
             "stage": g.get("stage"), "family": g.get("family"),
             "paired_canonical_evaluation_complete": (g.get("coverage") or {}).get("paired_canonical_evaluation_complete")} for g in paired_groups],
            "registry_order")
    if plans is not None:
        # Every available center plan with the parent a Proton card must name.
        out["proton_plans"] = index("proton_plans", [
            {k: p.get(k) for k in ("center_plan_id", "parent_ref", "origin_parent_key", "family", "stage",
                                   "reservation_status")} for p in plans], "his_first_then_registry_order")
    if history_summaries:
        out["parent_history"] = index("parent_history", [
            {"parent_identity": row["parent_identity"], "detail_ref": ref.to_dict(), "summary": row["summary"]}
            for ref, row in entries if row.get("schema") == "trex.parent-execution-history.v1"], "parent_identity")
    return out


ARCHIVE_OMITTED_KEYS = ("input_rows", "detail_refs", "paired_proton_groups", "evaluation_state")


def archived_context(context) -> dict:
    """Compact form of a decision context for the EvidenceSummary archive.

    Rows, refs and paired groups are immutable snapshot entries
    (``evidence_snapshots/<snapshot_id>.json``); archiving them again every tick
    would make storage O(ticks x rows) and make every later projection re-parse them all.
    The record keeps the full context hash and each omitted value's hash/count.
    evaluation_state is stored once on EvidenceSummary; its exact frozen lookup
    remains summary_ref field evaluation_state, not the current ledger state.
    """
    if not context or "context_sha256" not in context:
        return context
    out = {k: v for k, v in context.items() if k not in ARCHIVE_OMITTED_KEYS}
    supply = out.get("parent_supply")
    if isinstance(supply, dict) and isinstance(supply.get("admissions"), list):
        out["parent_supply"] = {**supply, "admissions": {"archived_count": len(supply["admissions"]),
                                                         "sha256": digest(supply["admissions"])}}
    out["archive_form"] = {
        "profile": "archived_decision_summary", "full_context_sha256": context["context_sha256"],
        "omitted": {k: {"count": len(context[k]), "sha256": digest(context[k])}
                    for k in ARCHIVE_OMITTED_KEYS if isinstance(context.get(k), (list, dict))},
        "source": f"evidence_snapshots/{context.get('snapshot_id')}.json holds omitted rows/refs and summary_ref field evaluation_state"}
    return out


def _previous_detail_refs(adapter, previous) -> dict:
    """Key -> row hash of the previous decision's snapshot refs (full or compact archive form)."""
    if not previous:
        return {}
    if isinstance(previous.get("detail_refs"), list):
        refs = previous["detail_refs"]
    else:
        try:
            path = adapter.archive.root / "evidence_snapshots" / f"{previous['snapshot_id']}.json"
            refs = [entry["ref"] for entry in json.loads(path.read_text())["entries"]]
        except (OSError, KeyError, ValueError, TypeError):
            return {}
    return {RecordRef(**r).key: r["row_sha256"] for r in refs}


def name_mouse_item_metrics(view: dict) -> dict:
    """Compact observation items name mouse metrics as advisory_mouse_designs does.

    The receipt and its snapshot row keep their stored keys; observation protocol sources are not modified.
    """
    from ..observations.memory import mouse_metrics_view
    for item in view.get("items") or []:
        if item.get("kind") == 'mouse_refold' and isinstance(item.get("metrics"), dict):
            item["metrics"] = mouse_metrics_view({"metrics": item["metrics"], "rmsd_definition": item.get("rmsd_definition"),
                                                  "protocol_id": item.get("protocol_id")})["metrics"]
    return view


def observation_protocol_view(adapter) -> dict:
    """Configured observation protocols with qualification/executability from receipts."""
    from ..observations import protocols
    from .observation_descriptions import annotate
    try:
        return annotate(adapter, protocols.view(adapter))
    except Exception as exc:  # noqa: BLE001 - an unreadable bundle makes every advisory protocol unavailable
        configured = protocols.configured(adapter)
        return {pid: ({**cfg} if cfg.get("kind") == "af2_refold" else
                      {"kind": cfg.get("kind"), "registered": False, "qualified": False, "executable": False,
                       "unavailable_reason": f"{type(exc).__name__}: {exc}"[:300]})
                for pid, cfg in configured.items()}


def observation_action_schema(view, config=None) -> dict:
    """evaluate_more text: tail form always; explicit observation_requests only when executable now."""
    from ..observations.requests import ITEM_SCHEMA
    from .tranches import evaluation_tranche_size
    tail = (f"subject=batch; additional_unique_sequences ({evaluation_tranche_size(config)} when omitted; the controller admits at most the remaining "
            "distinct tail and reports the admitted count)")
    from ..observations.protocols import execution_available
    executable = sorted(pid for pid, p in view.items() if execution_available(p))
    if not executable:
        return {"evaluate_more": tail + "; explicit observation_requests: no executable observation protocol now"}
    return {"evaluate_more": tail + " OR observation_requests (never both): explicit typed inputs for executable "
                                    "protocols " + ", ".join(executable) + "; advisory results never mint strict/SU",
            "observation_request_item": {**ITEM_SCHEMA, "fields": {**ITEM_SCHEMA["fields"],
                "kind": "|".join(sorted({row["kind"] for pid, row in view.items()
                                         if pid in executable}))}}}


def generation_budget_guidance(remaining, unit, tranche_size, *, show_pair=False):
    """Describe the existing initial AF2 reservation; this text grants no resources."""
    guidance = ("Size generation to the shared balance after initial AF2/retries. Compare with the GPU-h of "
                "comparable past launches, including launches that produced zero outputs. "
                "max_generation_gpu_h_now is a per-candidate generation ceiling.")
    if remaining <= tranche_size * unit:
        # Use the same multiplication as initial quota pricing. Leave positive room
        # for native generation, including at exact multiples of the evaluation unit.
        count = sum(n * unit < remaining for n in range(1, tranche_size + 1))
        guidance = (f"Exact-count GPU methods: at most {count} outputs leave room for generation now "
                    f"({remaining:.6g} GPU-h free, {unit:.6g} per initial AF2 incl. retries). "
                    "Fixed-tranche GPU jobs cannot fit. Compare with the GPU-h of comparable past launches, "
                    "including launches that produced zero outputs; cap zero means wait or choose a smaller "
                    "feasible job.")
    if show_pair:
        combined = max(0., remaining - 2 * (tranche_size * unit))
        guidance += (f" For two ordinary GPU launches reserving {tranche_size} initial AF2 "
                     f"per launch, about {combined:.6g} GPU-h is left for generation across both.")
    return "native_generation_only; " + guidance


def decision_focus(adapter, evidence, context, *, previous=None, scan=True):
    """Changes are relative to the previous archived decision input, not a claim
    that its proposals were executed. No derived metric is a biological verdict.
    ``previous`` is the caller's single archive scan; index rows are
    presentation and never reported as changed evidence. Execution-example receipts
    likewise summarize their raw source rows; they are not additional observations.
    """
    from .tranches import MAX_ATTEMPTS, evaluation_tranche_size
    from ..campaign_profiles import STRUCTURAL_GOAL_PROFILE
    generic = context.get('profile') == STRUCTURAL_GOAL_PROFILE
    ph_selected = PROTON_FAMILY in (context.get('capabilities') or context.get('methods') or {})
    tranche_size = evaluation_tranche_size(adapter.config)
    if previous is None and scan:
        for row in adapter.archive.iter_records(EvidenceSummary, copy_records=False):
            prior = row.task_context
            if row.target_id == evidence.target_id and prior.get("profile") == campaign_contract.goal_profile():
                previous = prior
    old_refs = _previous_detail_refs(adapter, previous)
    current = {RecordRef(**r).key: r for r in context["detail_refs"]
               if r["kind"] != "evidence" and not str(r["local_id"]).startswith("index:")
               and not (r["kind"] == "receipt" and str(r["local_id"]).startswith("execution:"))}
    changed = [r for key, r in current.items() if key in old_refs and old_refs[key] != r["row_sha256"]]
    added = [r for key, r in current.items() if key not in old_refs]
    ledger = context["evaluation_state"]
    batches = ledger["batches"]
    supply = context["parent_supply"]
    blockers = []
    if ledger["barrier"]["blocks_planning"]:
        # A launch still running elsewhere is not a blocker; only the safety
        # terms are. Planning is asynchronous and runs on the evidence available now.
        blockers.append("New generation is held by the current safety/consistency barrier; inspect "
                        "task_context.evaluation_state.barrier for the active cause and use "
                        "existing-work controls where applicable.")
    if not any(c["executable"] for c in context["capabilities"].values()):
        blockers.append("No currently executable generation method.")
    ph_parents = ((context.get("supply_signals") or {}).get("ph") or {}).get("PH_admissible_parents") or {}
    # Under the structural rules the pH lane is not a campaign bottleneck;
    # PH-parent supply stays evidence (supply_signals.ph).
    if ph_selected and ph_parents.get("status") != "measured" and not modern_reasoning():
        blockers.append("PH parent eligibility is unassessed; numeric thresholds alone grant no admission.")
    if (not generic or ph_selected) and (supply.get("lane_status") == "unavailable" or supply.get("lane_reasons")):
        blockers.append("pH redesign lane not executable: " + "; ".join(supply.get("lane_reasons") or ["unavailable"]))
    remaining = ledger["total_gpu_h"] - ledger["spent_gpu_h"] - ledger["reserved_gpu_h"]
    # Measured evaluation reservation (opt-in): the ledger states the current per-attempt amount.
    measured = ledger.get("evaluation_reservation")
    attempt_reserve = (measured["attempt_reserve_gpu_h"] if measured
                       else adapter.config["canonical_evaluation_attempt_cap_s"] / 3600)
    result = {"comparison_scope": "previous archived decision input; execution is recorded separately",
        "previous_snapshot_id": previous.get("snapshot_id") if previous else None,
        "changes": {"added_count": len(added), "changed_count": len(changed),
                    "added_refs": added[-16:], "changed_refs": changed[-16:],
                    "refs_shown_limit_per_kind": 16},
        "bottlenecks": blockers,
        # Per-launch evaluation obligation. Not a blocker: planning is
        # asynchronous and these launches' rows simply are not evidence yet.
        "evidence_readiness": {
            "launch_evaluation_obligation": f"min({tranche_size}, that launch's unique final sequences) canonical L admitted "
                                            "and settled, that launch's round sealed, and at least one valid L; "
                                            "required_canonical_evaluations/admitted_canonical_evaluations per batch are its terms; "
                                            "a launch whose finals were all claimed by other launches owes none "
                                            "and has no evidence of its own (evidence_status "
                                            "all_claimed_by_other_launches)",
            "launches_ready": sum(1 for b in batches.values() if b.get("evidence_ready")),
            "launches_awaiting_evidence": sum(1 for b in batches.values() if not b.get("evidence_ready")
                                              and b.get("evidence_status") != "all_claimed_by_other_launches"),
            "launches_all_claimed_by_other_launches": sum(
                1 for b in batches.values() if b.get("evidence_status") == "all_claimed_by_other_launches"),
            "launches_below_obligation": sum(1 for b in batches.values()
                                             if b.get("admitted_canonical_evaluations", 0) < b.get("required_canonical_evaluations", 0)),
            # Name them, so the packed core can carry *which* launches are short
            # and not only how many. Sorted for a stable presentation hash.
            "below_obligation_batch_ids": sorted(
                b for b, s in batches.items()
                if s.get("admitted_canonical_evaluations", 0) < s.get("required_canonical_evaluations", 0)),
            "scope": "Evidence quality standard, not a wait condition; running launches never hold planning. "
                     "A launch below its obligation stays short until evaluate_more admits the rest."},
        "tail": {"unselected_sequences_per_batch_sum": sum(b["unselected_tail"] for b in batches.values()),
                 "scope": "Sum over batches; cross-batch overlap possible. Not a campaign unique count."},
        "resources": {"total_GPU_h": ledger["total_gpu_h"], "spent_GPU_h": ledger["spent_gpu_h"],
            "reserved_GPU_h": ledger["reserved_gpu_h"], "remaining_gpu_h": remaining,
            "ph_limits": ledger.get("ph_limits"), "ph_spent_plus_committed": ledger.get("ph_spent_plus_committed"),
            "native_plus_L_reservation_required": True},
        "affordable_options": {"qualified_families": [k for k, c in context["capabilities"].items() if c["executable"]],
            "canonical_evaluation_per_attempt_cap_gpu_h": adapter.config["canonical_evaluation_attempt_cap_s"] / 3600,
            "canonical_evaluation_max_attempts_per_sequence": MAX_ATTEMPTS,
            "canonical_evaluation_reservation_per_unique_sequence_gpu_h": attempt_reserve * MAX_ATTEMPTS,
            "initial_tranche_max_unique_sequences": tranche_size,
            "canonical_evaluation_initial_batch_reservation_gpu_h": tranche_size * attempt_reserve * MAX_ATTEMPTS,
            **({"complexa_inline_evaluation_reservation_gpu_h": 0.,
                "complexa_inline_evaluation": "A Complexa launch is judged by its own AF2 check and reserves no "
                                              "canonical L"}
               if complexa_inline_profile(getattr(adapter, "observation_profile", None)) else {}),
            **({"canonical_evaluation_reservation_basis": (
                f"measured: {measured['quantile']:.0%} of {measured['measured_attempts']} finished evaluation attempts"
                if measured["measured_attempts"] >= measured["min_attempts"] else
                f"none until {measured['min_attempts']} evaluation attempts have finished; launches are not held "
                "for an unmeasured evaluation cost")} if measured else {}),
            "resource_increment_gpu_h_scope": "native_generation_only; max_generation_gpu_h_now is the ceiling for one GPU candidate after reserving its initial evaluations. Zero leaves no generation budget. Candidates share one balance, rechecked at commit.",
            "reservation_rule": "Sum native increments + new L/retry reservations + protected unused pH allocation must fit remaining unreserved budget. These are commitments, not measured costs.",
            "status": "Validate proposed native work plus L/retry commitment; capability alone is not affordability."},
        "portfolio": {'status': 'declared_goals_unassessed', 'experimental_endpoints': 'unmeasured',
            'unresolved': [g['id'] for g in context['goal'].get('secondary_goals', [])]}}
    shared_goal_budget = (ledger.get('ph_limits') or {}).get('scope') == 'campaign'
    if modern_reasoning():
        options = result["affordable_options"]
        launch_slots = context.get("dispatch_slots", 0) + context.get("standby_requested", 0)
        show_pair = (launch_slots >= 2 and context.get("review_scope") != "existing_work_control_only"
                     and not ledger["barrier"]["blocks_planning"]
                     and (not ledger.get("ph_limits") or shared_goal_budget))
        options["resource_increment_gpu_h_scope"] = generation_budget_guidance(
            remaining, options["canonical_evaluation_reservation_per_unique_sequence_gpu_h"],
            tranche_size, show_pair=show_pair)
    if shared_goal_budget or not ph_selected:
        resources = result['resources']
        resources['remaining_unreserved_GPU_h'] = resources.pop('remaining_gpu_h')
        if not ph_selected:
            resources.pop('ph_limits')
            resources.pop('ph_spent_plus_committed')
        result['affordable_options']['reservation_rule'] = (
            'Sum native increments + new L/retry reservations must fit remaining unreserved budget. '
            'These are commitments, not measured costs.')
    return result


def resolve_context_refs(adapter, context, refs):
    """Use an operator-bound archive; model-supplied refs are never file paths."""
    from ..decision_context import LIMITS
    from ..identity import ContextIntegrityError, SnapshotReadError
    if context["archive_id"] != adapter.origin or digest({k: v for k, v in context.items() if k != "context_sha256"}) != context["context_sha256"]:
        raise ContextIntegrityError("Context belongs to another archive or changed")
    if not isinstance(refs, list) or not 1 <= len(refs) <= LIMITS["max_refs_per_lookup"]:
        raise ValueError("Invalid context reference count")
    # The bound snapshot itself: missing, malformed or changed is integrity, never a refusal. Any
    # other storage read error (an OSError other than a missing file) says nothing about its content:
    # it ends the role call as SnapshotReadError (never a lookup refusal) and the controller retries
    # the planning tick.
    try:
        snapshot = load_snapshot(adapter, context["snapshot_id"])
    except ContextIntegrityError:
        raise
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        raise ContextIntegrityError(f"Bound evidence snapshot unreadable: {type(exc).__name__}: {exc}") from exc
    except OSError as exc:
        raise SnapshotReadError(f"Bound evidence snapshot read failed: {type(exc).__name__}: {exc}") from exc
    from ..evidence_pages import project_page, validate_request
    from .. import context_discovery
    structural = [isinstance(ref, dict) and "structure_summary_of" in ref for ref in refs]
    if any(structural):  # the controller's fixed summary of an archived canonical-L output
        if not all(structural):
            raise ValueError("Cannot mix structure-summary and other requests")
        from ..structure_summary import summarize
        targets = [RecordRef(**ref["structure_summary_of"]) for ref in refs]
        if any(target.kind != "result" for target in targets):
            raise ValueError("A structure summary needs a result ref")
        if len({digest(target.to_dict()) for target in targets}) != len(targets):
            raise ValueError("Duplicate context references")
        entries = [{"ref": target.to_dict(), "structure_summary": summarize(snapshot.resolve(target))}
                   for target in targets]
        size = len(json.dumps(entries, sort_keys=True).encode())
        if size > LIMITS["max_expanded_bytes"]:
            raise ContextTooLarge(size, LIMITS["max_expanded_bytes"], entries)
        return entries
    scoped = [isinstance(ref, dict) and "collection" in ref for ref in refs]
    if any(scoped):
        if len(refs) != 1:
            raise ValueError("One scope selector per lookup; no mixed requests")
        entries = [context_discovery.resolve(refs[0], context, snapshot)]
        size = len(json.dumps(entries, sort_keys=True).encode())
        if size > LIMITS["max_expanded_bytes"]:
            raise ContextTooLarge(size, LIMITS["max_expanded_bytes"], entries)
        return entries
    paged = [isinstance(ref, dict) and "ref" in ref for ref in refs]
    if any(paged) and not all(paged):
        raise ValueError("Cannot mix page and full-row requests")
    if all(paged):
        requests = [validate_request(ref) for ref in refs]
        from ..evidence_pages import page_field_path
        entries = []
        for req in requests:
            row = snapshot.resolve(RecordRef(**req['ref']))
            report = None
            if page_field_path(req['field'])[:3] == ('artifacts', 'target_diagnostics', 'metrics'):
                from ..target_context import active_context
                from ..campaign_objective import diagnostic_groups
                from ..target_diagnostics import read_report, selected_metrics
                from ..identity import require_digest
                if req['ref']['kind'] != 'result':
                    raise ValueError('Target diagnostics unavailable: an exact result reference is required')
                active = active_context(row['target_id'])
                groups = diagnostic_groups(active[0]) if active else set()
                if not groups:
                    raise ValueError('Target diagnostics unavailable: no diagnostic group selected for active goals')
                artifacts = row.get('artifacts') or {}
                if not artifacts.get('target_diagnostics'):
                    raise ValueError('Target diagnostics unavailable: no attached report')
                require_digest(artifacts.get('target_diagnostics_sha256'))
                report = read_report(ResultRecord(**row), include_propka=False)
                if report is None or report.get('status') != 'computed' or not isinstance(report.get('metrics'), dict):
                    raise ValueError('Target diagnostics unavailable: no computed base-report metrics')
                report = {**report, 'metrics': selected_metrics(report['metrics'], groups)}
            entries.append(project_page(context['snapshot_id'], req, row, diagnostic_report=report))
    else:
        entries = [{"ref": ref, "row": snapshot.resolve(RecordRef(**ref))} for ref in refs]
    if len({digest(ref) for ref in refs}) != len(refs):
        raise ValueError("Duplicate context references")
    size = len(json.dumps(entries, sort_keys=True).encode())
    if size > LIMITS["max_expanded_bytes"]:
        raise ContextTooLarge(size, LIMITS["max_expanded_bytes"], entries)
    return entries


class ContextTooLarge(ValueError):
    """An unservable lookup with its sizes and the largest top-level fields of each row
    (so the model can page the row by field instead of repeating the full-row request)."""

    FIELDS_SHOWN = 6

    def __init__(self, size, limit, entries):
        super().__init__(f"Context details exceed byte limit ({size} > {limit} bytes)")
        self.size, self.limit = size, limit
        self.detail = []
        for entry in entries:
            row = entry.get("row") if "row" in entry else entry.get("data")
            fields = sorted(((len(json.dumps(v, sort_keys=True)), k) for k, v in row.items()), reverse=True)\
                if isinstance(row, dict) else []
            ref = entry.get("ref") or (entry.get("request") or {}).get("ref") or {}
            self.detail.append({"local_id": str(ref.get("local_id"))[:80],
                                "bytes": len(json.dumps(entry, sort_keys=True)),
                                "largest_fields": [[k, n] for n, k in fields[:self.FIELDS_SHOWN]]})


def load_snapshot(adapter, snapshot_id):
    from ..identity import ContextIntegrityError, require_digest
    from ..proton.cache import signature
    path = adapter.archive.root / "evidence_snapshots" / f"{require_digest(snapshot_id)}.json"
    key = (snapshot_id, signature(path))
    cached = getattr(adapter, '_snapshot_read_cache', None)
    if key[1] is not None and cached is not None and cached[0] == key:
        return cached[1]
    data = json.loads(path.read_text())
    snapshot = EvidenceSnapshot([(RecordRef(**entry["ref"]), entry["row"]) for entry in data["entries"]])
    if snapshot.snapshot_id != snapshot_id:
        raise ContextIntegrityError("Snapshot content hash mismatch")
    if signature(path) == key[1]:
        # One snapshot per adapter, not an ever-growing whole-campaign cache.
        # EvidenceSnapshot owns its rows and resolve() returns a private view.
        adapter._snapshot_read_cache = (key, snapshot)
    return snapshot


def parent_geometry(adapter, row):
    """Bind redesign to measured design input; never rebase on an L prediction."""
    check_planning_work()
    expected = {}
    artifacts = row.get("artifacts", {})
    source = artifacts.get("pdb_path") or artifacts.get("cif_path")
    reference = artifacts.get("metric_reference_pdb") or source
    basis = "native_design_input"
    if row.get("method_family") == "structure_refilter":
        path = artifacts.get("af2_report_path")
        unavailable = {"frozen_parent": None, "frozen_metric_reference": None,
                       "frozen_parent_basis": "unavailable_L_design_input"}
        if not path:
            return unavailable
        measured = _measured_design_input(Path(path), artifacts.get("af2_report_sha256"))
        if measured is None:
            return unavailable
        source, reference, input_sha256, reference_sha256 = measured
        expected = {"frozen_parent": input_sha256, "frozen_metric_reference": reference_sha256}
        basis = "measured_design_input_not_prediction"
    frozen = {"frozen_parent": None, "frozen_metric_reference": None, "frozen_parent_basis": basis}
    if source and Path(source).is_file():
        saved_paths = {}
        for key, path in (("frozen_parent", source), ("frozen_metric_reference", reference)):
            path = Path(path)
            if path not in saved_paths:
                saved_paths[path] = _frozen_copy(adapter, path)
            saved_path, saved_sha = saved_paths[path]
            if key in expected and saved_sha != expected[key]:
                raise ValueError("Measured design input/reference changed during freeze")
            frozen[key] = {"path": saved_path, "sha256": saved_sha}
    check_planning_work()
    return frozen


def _measured_design_input(path: Path, report_sha256):
    """``(input_pdb, metric_reference_pdb, input_sha256, metric_reference_sha256)`` of an L row's
    exact AF2 report, or None when its metric audit did not pass. Raises ValueError for a
    changed report, input or reference.

    The outcome is reused while the report, the input and the reference keep their exact file
    identity (``trex.file_memo``); otherwise, and after any error, everything is read and hashed
    again."""
    from .. import file_memo

    def verify():
        import hashlib
        report_bytes = path.read_bytes()
        if hashlib.sha256(report_bytes).hexdigest() != report_sha256:
            raise ValueError("Redesign parent needs its exact AF2 report")
        report = json.loads(report_bytes.decode("utf-8"))
        if report.get("metric_audit", {}).get("status") != "passed":
            return None, []
        source = report["input_pdb"]
        reference = report["metric_audit"]["metric_reference_pdb"]
        if (file_sha256(Path(source)) != report["execution_input"]["input_sha256"]
                or file_sha256(Path(reference)) != report["metric_audit"]["metric_reference_sha256"]):
            raise ValueError("Measured design input/reference changed")
        return ((source, reference, report["execution_input"]["input_sha256"],
                 report["metric_audit"]["metric_reference_sha256"]), [source, reference])
    return file_memo.remember("measured_design_input", (str(path), report_sha256), [path], verify)


def _frozen_copy(adapter, path: Path) -> tuple:
    """``(str(adapter._freeze(path)), sha256 of the copy)`` for ``parent_geometry``.

    For the controller's own ``_freeze`` the pair is reused while both the source file and its
    frozen copy keep their exact file identity (``trex.file_memo``); any change, or a first sight,
    runs the full freeze (its lock, integrity check and errors) and hash again. Other adapters
    (test doubles) always take the uncached path."""
    from .tranche_controller import TrancheController
    if getattr(type(adapter), "_freeze", None) is not TrancheController._freeze:
        saved = adapter._freeze(path)
        return str(saved), file_sha256(saved)
    from .. import file_memo

    def freeze():
        saved = adapter._freeze(path)
        return (str(saved), file_sha256(saved)), [saved]
    return file_memo.remember("frozen_copy", (str(adapter.archive.root), str(path)), [path], freeze)


def validate_parent(adapter, candidate):
    contract = candidate.intent_contract
    if not contract:
        raise ValueError("Adaptive candidate lost its intent contract")
    ref = contract.get("execution_parent_ref")
    if ref is None:
        if candidate.parent_result_id is not None:
            raise ValueError("Unregistered execution parent")
        return
    typed = RecordRef(**ref)
    if typed.archive_id != adapter.origin or typed.local_id != candidate.parent_result_id:
        raise ValueError("Execution parent namespace mismatch")
    expected = load_snapshot(adapter, contract["snapshot_id"]).resolve(typed)
    rows = [row for row in adapter.archive.iter_records(ResultRecord) if row.result_id == typed.local_id]
    if len(rows) != 1 or to_jsonable(rows[0]) != expected:
        raise ValueError("Execution parent changed since planning")
    frozen = contract.get("frozen_parent")
    if not frozen or file_sha256(Path(frozen["path"])) != frozen["sha256"]:
        raise ValueError("Frozen parent geometry changed")
    geometry = parent_geometry(adapter, expected)
    if any(contract.get(key) != geometry[key] for key in ("frozen_parent", "frozen_metric_reference")):
        raise ValueError("Redesign geometry/reference differs from measured design input")
    return Path(frozen["path"]), typed.local_id


def restore_approved_order(queue, state, *, waves=None):
    """Restore rank within each recovered wave, preserving intervening jobs."""
    positions_by_wave = {}
    for index, cid in enumerate(queue):
        wave = state["batches"].get(cid, {}).get("wave_request_id")
        if wave is not None and (waves is None or wave in waves):
            positions_by_wave.setdefault(wave, {})[cid] = index
    for wave, positions in positions_by_wave.items():
        approved = state.get("scientific_decisions", {}).get(wave, {}).get("approved_candidate_ids", ())
        ranked = [cid for cid in approved if cid in positions]
        for index, cid in zip(sorted(positions[cid] for cid in ranked), ranked):
            queue[index] = cid


def queue_approved_generation(adapter, pending, *, candidate_ids=None):
    """Project committed generation into the queue, optionally only the named outbox rows.

    A controller admission during a provider call may project its own row while that
    call is still appending the launches from its separate transaction.
    """
    from ..archive import _reconstruct
    from ..schemas import ActionCandidate, LaunchDecision
    if candidate_ids is None:
        state = adapter.ledger.read()
        adapter.ledger.materialize_pilot_budgets()
    else:
        candidate_ids = tuple(candidate_ids)
        state = adapter.ledger._read_view()
        if any(state["batches"][cid].get("pilot_budget_receipt") for cid in candidate_ids):
            adapter.ledger.materialize_pilot_budgets()
    # Read-only: these rows are only compared (membership and ``!=``), so they are borrowed.
    candidates = {c.candidate_id: c for c in adapter.archive.iter_records(ActionCandidate, copy_records=False)}
    launches = {c.candidate_id: c for c in adapter.archive.iter_records(LaunchDecision, copy_records=False)}
    reserved = {}
    batches = state["batches"]
    selected_ids = batches if candidate_ids is None else candidate_ids
    for cid in selected_ids:
        batch = batches[cid]
        if batch.get("approved_candidate") is None:
            continue
        if batch["dispatch_state"] != "reserved" or batch.get("stop_requested"):
            if cid in pending:
                pending.remove(cid)
            continue
        reserved[cid] = batch

    recovered = [cid for cid in reserved if cid not in pending]
    queue = [*pending, *recovered]
    if recovered:
        restore_approved_order(queue, state, waves={reserved[cid].get("wave_request_id") for cid in recovered})

    for cid in queue:
        if cid not in reserved:
            continue
        batch = reserved[cid]
        candidate = _reconstruct(ActionCandidate, batch["approved_candidate"])
        if cid in candidates and candidates[cid] != candidate:
            raise ValueError("Approved outbox candidate conflicts with archive")
        if cid not in candidates:
            adapter.archive.append(candidate)
        launch = _reconstruct(LaunchDecision, batch["approved_launch"])
        if cid in launches and launches[cid] != launch:
            raise ValueError("Approved outbox launch conflicts with archive")
        if cid not in launches:
            adapter.archive.append(launch)
    pending[:] = queue


def derived_request_completion(adapter, hypothesis, *, state=None):
    """Presentation of verified request progress, never a belief/support label."""
    requested = {row["request_id"] for row in hypothesis.requested_observations}
    receipts = question_receipts(adapter, hypothesis, state=state) if requested else []
    if any(row["request_id"] not in requested for row in receipts):
        raise ValueError("Receipt belongs to another question")
    if len({row["request_id"] for row in receipts}) != len(receipts):
        raise ValueError("Ambiguous question receipt")
    complete = {row["request_id"] for row in receipts if row["status"] == "complete"}
    return {"observation_request_status": (
                "observed" if requested and complete == requested else
                "incomplete" if receipts else "unobserved"),
            "request_receipts": receipts}


def review_comparison(adapter, evidence, state, work_view, capabilities) -> None:
    """Add to each running launch of the active-work view its strict successes so far and its family's row of
    the family comparison (recorded facts and their interval; no projection of future SU)."""
    import collections
    from ..evidence.family_comparison import compare
    from ..evidence.route_views import family_accounting
    from ..schemas import ResultRecord
    running = {bid: row for bid, row in work_view['items'].items() if row.get('state') == 'claimed'}
    if not running:
        return
    strict = collections.Counter()
    for record in adapter.archive.iter_records(ResultRecord, copy_records=False):
        bins = record.bins or {}
        if bins.get('canonical_evaluation_class') == 'strict' and bins.get('generation_launch_id') in running:
            strict[bins['generation_launch_id']] += 1
    accounting = family_accounting({'family_route_accounting': evidence.family_route_accounting,
                                    'route_ledger': evidence.route_ledger})
    enabled = [family for family, cap in capabilities.items() if isinstance(cap, dict) and cap.get('executable')]
    comparison = compare(accounting, enabled)
    for bid, row in running.items():
        family = row.get('method') or (state['batches'].get(bid) or {}).get('method_family')
        fam = comparison['families'].get(family) or {}
        row['strict_so_far'] = strict.get(bid, 0)
        row['family_evidence'] = {k: fam.get(k) for k in ('evidence', 'route_gpu_h', 'evaluated', 'strict', 'su',
                                                          'su_per_gpu_h', 'su_per_gpu_h_90') if k in fam}
    work_view['comparison_meaning'] = (
        "strict_so_far counts this launch's canonical strict successes. family_evidence is the launch family's row of "
        "evidence.family_comparison (recorded GPU-h, evaluated designs, strict rows, SU, SU per GPU-h and its 90% "
        "interval, evidence label); compare it with evidence.family_comparison.best_family. A not_ruled_out family "
        "is not shown as worse.")


def controller_copy(batch) -> bool:
    """A batch the controller started as a copy of an approved setup (SU repeat or idle fill)."""
    return isinstance(batch.get("su_repeat_origin"), dict)


def question_receipts(adapter, hypothesis, *, state=None):
    """Derive request completion from one admitted ledger snapshot, never prose.

    Only the question's own launches count. Controller copies of its setup (SU repeat, idle fill)
    carry the same candidate but were not requested by the question; their results reach the
    route and family tables, not this question's completion."""
    state = adapter.ledger.read() if state is None else state
    batches = [batch for batch in state["batches"].values()
               if not controller_copy(batch)
               and hypothesis.hypothesis_id in candidate_hypothesis_ids(
                   batch.get("approved_candidate"), archive_id=getattr(adapter, "origin", None))]
    if not batches:
        from ..observations.ingest import question_receipts as observation_question_receipts
        return observation_question_receipts(adapter, hypothesis, state=state)  # explicit-input requests
    from ..observations.protocols import configured, execution_available
    from ..observations.requests import normalize_item
    protocol_configs = configured(adapter)
    receipts = []
    for raw_request in hypothesis.requested_observations:
        request = normalize_item(raw_request)
        if request.get("kind") != "af2_refold" or request.get("input_role") != "generated_descendants":
            # Registered advisory/paired adapters append their own verified
            # completion contracts; absence never counts as an observation.
            continue
        protocol = protocol_configs.get(request["protocol_id"], {})
        if not execution_available(protocol) or protocol.get("kind") != "af2_refold":
            continue
        observations = {oid: state["obligations"][oid] for b in batches for oid in b["observation_ids"]}
        sealed = all(state["rounds"][rid]["tranche_sealed"] for b in batches for rid in b["round_ids"])
        complete = bool(observations) and sealed and all(o["status"] == "complete" for o in observations.values())
        # Paired blocks: every arm has complete L or a recorded inadmissible endpoint
        # (the ledger's paired_L_complete excludes recorded inadmissible arms,
        # which are never L observations and never counted as complete L).
        paired = [adapter.ledger._batch_summary(state, b["candidate_id"]) for b in batches
                  if b.get("admission_mode") == "paired_block"]
        if any(not summary["paired_canonical_evaluation_complete"] for summary in paired):
            complete = False
        if observations or any(b["batch_sealed"] for b in batches):
            receipt = {"request_id": request["request_id"], "status": "complete" if complete else "incomplete",
                "protocol_id": request["protocol_id"], "obligation_ids": sorted(observations),
                "receipt_refs": [o["receipt_ref"] for o in observations.values() if o["status"] == "complete"]}
            if paired:
                receipt["paired_inadmissible_design_keys"] = sorted(
                    key for summary in paired for key in summary["paired_inadmissible_design_keys"])
            receipts.append(receipt)
    # Explicit-input requests complete only from verified observation receipts.
    from ..observations.ingest import question_receipts as observation_question_receipts
    receipts.extend(observation_question_receipts(adapter, hypothesis, state=state))
    return receipts


def review_signature(state, batch_id) -> list:
    """New information a control review can react to: the launch's native
    finals and invalid finals, and the status of its canonical L and observations.
    The LLM's own lease changes are not new information."""
    batch = state["batches"][batch_id]
    from collections import Counter
    L = Counter(o["status"] for o in state["obligations"].values() if o.get("batch_id") == batch_id)
    observations = state.get("advisory_observations", {})
    observed = sorted(str((state["obligations"].get(oid) or observations.get(oid) or {}).get("status"))
                      for oid in batch.get("observation_ids", []))
    # Lists only: the signature is stored in the JSON ledger and compared after reading.
    return [len(batch.get("final_rows", [])), len(batch.get("invalid_finals", {})),
            sorted([status, count] for status, count in L.items()), observed]


def review_schedule(adapter, pool) -> dict:
    """Which running launches get an LLM control review now.

    A launch is considered once its review time has passed (``next_review_after_s``
    after its last review). The LLM is called only
    if the launch changed since that review (``review_signature``) or if its lease ends
    before the next review time would come; otherwise the timer is reset without a call
    (``unchanged``). Queued launches are not reviewed: their lease has not started
    and planning ticks can still stop them. ``signatures`` are the states the
    due reviews will see."""
    state = adapter.ledger.read()
    now = time.time()
    running = {slot.cand.candidate_id: slot.launched_at for slot in pool if slot.busy and slot.cand}
    due, unchanged, signatures = [], [], {}
    for bid, batch in state["batches"].items():
        if batch.get("stop_requested") or bid not in running:
            continue
        start = batch.get("last_review_at", running[bid])
        interval = batch.get("next_review_after_s", float("inf"))
        if start is None or now < start + interval:
            continue
        ends = [batch.get("lease_expires_at")]
        if isinstance(batch.get("cap_gpu_h"), (int, float)):
            ends.append(running[bid] + batch.get('cap_wall_h', batch["cap_gpu_h"]) * 3600)
        ends = [end for end in ends if isinstance(end, (int, float))]
        signature = review_signature(state, bid)
        reviewed = batch.get("reviewed_signature", [0, 0, [], []])
        if (ends and min(ends) - now <= interval) or signature != reviewed:
            due.append(bid)
            signatures[bid] = signature
        else:
            unchanged.append(bid)
    return {"due": due, "unchanged": unchanged, "signatures": signatures}


def mark_review_attempt(adapter, batch_ids, *, outcome, tick_id=None, signatures=None):
    now = time.time()
    def update(state):
        for bid in batch_ids:
            state["batches"][bid]["last_review_at"] = now
            if signatures and bid in signatures:
                state["batches"][bid]["reviewed_signature"] = copy.deepcopy(signatures[bid])
    adapter.ledger._mutate("scientific_review_attempt", {"batch_ids": batch_ids, "outcome": outcome,
        **({"tick_id": tick_id} if tick_id is not None else {})}, update)
