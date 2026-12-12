"""``evaluate_more.observation_requests``: validation and admission.

Runs inside the Supervisor decision transaction (``control_actions.apply_actions``)
on the locked tranche-ledger state. Each item names exactly one typed input
(``input_ref``: a native final of the subject batch, or that final's complete
canonical L receipt), a kind and a protocol ID listed as executable in the
decision snapshot. The controller - never the LLM - computes the exact request
key from the frozen input pose, metric reference, target scope, evaluator and
seed(s). An identical key reuses the existing observation.

``af2_refold`` with an unclaimed tail sequence admits a canonical primary L
obligation (the ordinary blocking L contract, with explicit selection).
Every other admitted observation is advisory and non-blocking unless the
protocol configuration explicitly allows and the item explicitly requests an
``explicit_blocking`` contract. Nothing here grants strict/SU or measures an
experimental endpoint.
"""
from __future__ import annotations
from .protocols import protocol_groups

import json
import uuid
from copy import deepcopy
from pathlib import Path

from ..identity import RecordRef, atomic_json, digest, pose_identity
from ..campaign_profiles import observation_axes_profile
from . import ledger as observation_ledger
from . import protocols
from .identity import pose_view, r_sequence_input, request_identity, request_key

MAX_REQUESTS_PER_ACTION = 16
ITEM_FIELDS = frozenset({"request_id", "kind", "protocol_id", "input_ref"})
OPTIONAL_FIELDS = frozenset({"blocking", "hypothesis_id", "sample_models", "sample_seeds"})
KINDS = frozenset({"af2_refold", "complex_prediction", 'mouse_refold', "energy_decomposition"})
ITEM_SCHEMA = {
    "fields": {"request_id": "unique string within the action", "kind": "|".join((kind) for kind in sorted(KINDS)),
               "protocol_id": "exact executable protocol ID from task_context.observation_protocols",
               "input_ref": "exact typed result ref (archive_id, kind=result, local_id, row_sha256) of a native final "
                            "of the subject batch, or of that final's complete canonical evaluation row"},
    "optional": {"hypothesis_id": "active card whose requested_observations this request answers",
                 "blocking": "true only when the protocol allows an explicit blocking contract",
                 "sample_models": "complex_prediction only: nonempty subset of observation_card.sample_plan.models",
                 "sample_seeds": "complex_prediction only: nonempty contiguous subset of observation_card.sample_plan.seeds"},
    "limits": f"1..{MAX_REQUESTS_PER_ACTION} items; never mixed with additional_unique_sequences",
    "semantics": "The controller computes exact keys; an identical key reuses the earlier observation. "
                 "Advisory observations do not extend the canonical evaluation barrier and never mint strict/SU. "
                 "Experimental endpoints stay unmeasured.",
}


class ObservationRejected(ValueError):
    def __init__(self, code, reason, **details):
        super().__init__(reason)
        self.code, self.details = code, details



def normalize_item(item):
    """Copy one current request without rewriting its authored identities."""
    return deepcopy(item)


def normalize_items(items):
    """Copy current requests without mutating input."""
    return [normalize_item(item) for item in items] if isinstance(items, list) else deepcopy(items)

def validate_items(items) -> None:
    """Schema check (raises ValueError -> typed ``schema_invalid``)."""
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_REQUESTS_PER_ACTION:
        raise ValueError(f"observation_requests must be a list of 1..{MAX_REQUESTS_PER_ACTION} items")
    seen = set()
    for item in normalize_items(items):
        if not isinstance(item, dict):
            raise ValueError("Observation request must be an object")
        if "input_role" in item:
            raise ValueError("input_role=generated_descendants belongs to generation cards, not evaluate_more")
        if ITEM_FIELDS - item.keys() or item.keys() - ITEM_FIELDS - OPTIONAL_FIELDS:
            raise ValueError("Observation request needs exactly request_id, kind, protocol_id, input_ref "
                             "(optional hypothesis_id, blocking)")
        if not isinstance(item["kind"], str) or item["kind"] not in KINDS:
            raise ValueError("Unknown observation kind")
        for key in ("request_id", "protocol_id"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(f"Observation request needs {key}")
        if item["request_id"] in seen:
            raise ValueError("Duplicate observation request_id in one action")
        seen.add(item["request_id"])
        try:
            input_ref = RecordRef.from_json(item["input_ref"])
        except ValueError as exc:
            raise ValueError(f"Observation input_ref must be a typed result ref: {exc}") from exc
        if input_ref.kind != "result":
            raise ValueError("Observation input_ref must be a typed result ref")
        if "blocking" in item and not isinstance(item["blocking"], bool):
            raise ValueError("blocking must be a boolean")
        if "hypothesis_id" in item and (not isinstance(item["hypothesis_id"], str) or not item["hypothesis_id"]):
            raise ValueError("hypothesis_id must be a nonempty string")
        for key, value_type in (("sample_models", str), ("sample_seeds", int)):
            if key in item:
                values = item[key]
                if (item['kind'] != 'complex_prediction' or not isinstance(values, list) or not values
                        or any(type(v) is not value_type for v in values) or len(set(values)) != len(values)):
                    raise ValueError(f'{key} needs a nonempty distinct list for complex_prediction')


def advisory_only(action) -> bool:
    """True when admission cannot create canonical/blocking work (may share a decision with a wave)."""
    items = normalize_items(action.get("observation_requests") or [])
    return bool(items) and all(isinstance(i, dict) and i.get("kind") != "af2_refold" and not i.get("blocking")
                               for i in items)


def _resolve_input(state, batch, snapshot, input_ref):
    try:
        snapshot.resolve(RecordRef(**input_ref))
    except ValueError as exc:
        raise ObservationRejected("observation_input_invalid", f"Observation input is not in the decision snapshot: {exc}")
    for row in batch["final_rows"]:
        if row["source_ref"] == input_ref:
            return row
    for oid in batch["observation_ids"]:
        obligation = state["obligations"][oid]
        if obligation.get("receipt_ref") == input_ref and obligation["status"] == "complete":
            for row in batch["final_rows"]:
                if row["source_ref"] == obligation["source_ref"]:
                    return row
    raise ObservationRejected("observation_input_invalid",
                              "Input is neither a native final nor a complete canonical L row of the subject batch")


def _verify_frozen(frozen):
    from ..af2_observation import file_sha256
    for path, sha in ((frozen["path"], frozen["file_sha256"]), (frozen["reference_path"], frozen["reference_sha256"])):
        try:
            actual = file_sha256(Path(path))
        except OSError as exc:  # Typed receipt, never an aborted tick
            raise ObservationRejected("observation_input_invalid", f"Frozen design input unreadable: {exc}") from exc
        if actual != sha:
            raise ObservationRejected("observation_input_invalid", "Frozen design input/reference changed")


def _expanded_identity(adapter, identity, frozen):
    from ..execution.tranches import expand_request_identity
    return expand_request_identity(adapter.archive.root, identity, frozen)


def _alias(item):
    item = normalize_item(item)
    return digest({"protocol_id": item["protocol_id"], "input_ref": item["input_ref"],
                   **{key: item[key] for key in ('sample_models', 'sample_seeds') if key in item}})


def _barrier_contract(item, config):
    if item.get("blocking"):
        if config.get("blocking_contract_allowed") is not True:
            raise ObservationRejected("observation_blocking_not_allowed",
                                      "This protocol has no explicit blocking contract; advisory observations never extend the barrier")
        return "explicit_blocking"
    return "advisory_non_blocking"


def _canonical(adapter, state, batch, row, item, context, decision_id):
    from ..execution.tranches import MAX_ATTEMPTS, TrancheLedger, _request_key, keys_with
    if item["protocol_id"] != (getattr(adapter, "observation_profile", "canonical_af2_target_aligned")):
        raise ObservationRejected("observation_unavailable", "af2_refold protocol must be the campaign canonical L profile")
    exact = [state["obligations"][oid] for oid in keys_with(state, "obligations", _request_key, row["request_key"])]
    if exact:
        obligation = exact[0]
        return {"mode": "existing_canonical_L", "obligation_id": obligation["obligation_id"],
                "status": obligation["status"], "created": False, "reused": True,
                "barrier_contract": "canonical_L_obligation", "reserved_gpu_h": 0.}
    if row["selection"] == "not_selected" and row["molecule_key"] not in state["claims"]:
        if state["evaluator_health"] != "healthy" or TrancheLedger._barrier(state)["blocks_planning"]:
            raise ObservationRejected("barrier_blocked", "Canonical L admission requires a healthy evaluator and no "
                                                        "unresolved safety condition",
                                      evaluator_health=state["evaluator_health"])
        if batch.get("admission_mode") == "paired_block":
            raise ObservationRejected("paired_contract", "Paired block has no unselected tranche tail")
        # This is tail admission for *this* batch, so it needs this
        # batch's committed L drained and its round sealed (a one-row tail round would
        # otherwise capture the launch's remaining finals). Until then the
        # request waits and is admitted by TrancheLedger.admit_deferred_tails.
        evidence = TrancheLedger._launch_evidence(state, batch["candidate_id"])
        if evidence["outstanding_canonical_L"] or not evidence["rounds_sealed"]:
            from ..execution.tranches import TailRejected
            try:
                waiting = TrancheLedger._defer_tail(state, batch["candidate_id"], {
                    "kind": "row", "request_id": f"observation:{decision_id}:{item['request_id']}",
                    "request_key": row["request_key"]})
            except TailRejected as exc:
                raise ObservationRejected(exc.code, str(exc)) from exc
            return {"mode": "deferred_canonical_admission", "obligation_id": None, "created": False,
                    "reused": False, "status": "waiting", "waiting_for": waiting["waiting_for"],
                    "barrier_contract": "canonical_L_obligation", "reserved_gpu_h": 0.,
                    "outstanding_canonical_L": evidence["outstanding_canonical_L"],
                    "rounds_sealed": evidence["rounds_sealed"]}
        rid = TrancheLedger._new_round(state, batch["candidate_id"], f"observation:{decision_id}:{item['request_id']}", 1)
        round_ = state["rounds"][rid]
        TrancheLedger._admit(state, batch, round_, row)
        TrancheLedger._seal(round_, "explicit_observation_request")
        oid = row.get("obligation_id")
        return {"mode": "canonical_primary_admission", "obligation_id": oid, "round_id": rid, "created": True,
                "reused": False, "status": state["obligations"][oid]["status"],
                "barrier_contract": "canonical_L_obligation",
                "reserved_gpu_h": state["obligations"][oid]["reserved_gpu_h"], "selection_basis": "explicit_observation_request"}
    # Same sequence, different pose: separate key, advisory, never primary/SU.
    # It runs on the AF2 observation worker; never reserve work no registered adapter can run.
    problem = protocols.execution_adapter_problem("observation_af2")
    if problem:
        raise ObservationRejected("observation_unavailable", f"Alternate-pose AF2 observation unavailable: {problem}")
    frozen = row["frozen_input"]
    _verify_frozen(frozen)
    record = {"frozen": {**frozen, "target_chains": list(frozen["chain_map"]["target_chains"]),
                         "binder_chain": frozen["chain_map"]["binder_chain"], "axes_profile": adapter.observation_profile,
                         "target_profile": adapter.target_profile},
              # Ledger rows reference the target profile blob; the record keeps the key's full identity.
              "identity": _expanded_identity(adapter, frozen["request_identity"], frozen), "key": row["request_key"],
              "family": "observation_af2",
              "cap_gpu_h": adapter.config["canonical_evaluation_attempt_cap_s"] / 3600, "max_attempts": MAX_ATTEMPTS,
              "mode": "alternate_pose_advisory_canonical_protocol",
              "spec_sha256": digest({"protocol_id": item["protocol_id"], "canonical_evaluator_profile": adapter.evaluator})}
    return record


def _mouse(adapter, state, batch, row, item, entry):
    from ..af2_observation import file_sha256
    from ..execution.tranches import MAX_ATTEMPTS
    from .mouse import prepare_configured_pose
    from .structure import StructureMappingError
    spec = protocols.spec(item["protocol_id"])
    config = entry["config"]
    frozen = row["frozen_input"]
    _verify_frozen(frozen)
    files = protocols.package_files(item["protocol_id"], config)
    pose = spec["initial_pose"]
    binding = config.get('target_binding') if spec.get('target_input') == 'campaign.target.mouse' else None
    target = ({'chains': binding['target_chains'], 'scope': binding['target_profile']['scope']}
              if binding is not None else spec["target_profile"])
    work = adapter.archive.root / "observations" / "prepared"
    work.mkdir(parents=True, exist_ok=True)
    temporary = work / f"mouse_{uuid.uuid4().hex}.pdb"
    try:
        if binding is None:
            raise StructureMappingError("Mouse observation requires the prepared target.mouse binding")
        receipt = prepare_configured_pose(design_pdb=Path(frozen['path']),
            design_chain_map=frozen['chain_map'], binding=binding, out_pdb=temporary)
        target['binder_chain'] = receipt['binder_chain']
        if list(adapter.target.chain_ids) != list(target["chains"]):
            raise StructureMappingError("Mouse profile chains differ from the campaign target chains")
        mouse_input = adapter._freeze(temporary)
    except (StructureMappingError, OSError, ValueError, KeyError) as exc:  # Typed rejection
        raise ObservationRejected("observation_input_invalid", f"Mouse initial pose rejected: {exc}")
    finally:
        temporary.unlink(missing_ok=True)
    receipt["output"]["path"] = str(mouse_input)
    receipt_path = work / f"pose_{receipt['output']['sha256']}.json"
    if not receipt_path.exists():
        atomic_json(receipt_path, receipt)
    receipt_frozen = adapter._freeze(receipt_path)
    chains = tuple(target["chains"])
    identity = pose_identity(mouse_input, target_chains=chains, binder_chain=target["binder_chain"])
    if identity["molecule_key"] != row["molecule_key"]:
        raise ObservationRejected("observation_input_invalid", "Mouse input binder differs from the requested molecule")
    profile = binding['target_profile']
    sha = file_sha256(mouse_input)
    request = request_identity(
        kind='mouse_refold', protocol_id=item["protocol_id"], protocol_spec_sha256=entry["protocol_spec_sha256"],
        molecule_key=row["molecule_key"], target=profile, input_pose=pose_view(identity), metric_reference=pose_view(identity),
        evaluator=adapter.evaluator, seeds=[spec["evaluator"]["seed"]], preparation="af2_refold_input_pdb_wildtype",
        extra={"design_input_pose_sha256": frozen["pose_sha256"], "correspondence": pose["correspondence"],
               "human_to_mouse_chain": receipt["human_to_mouse_chain"], "paired_ca_atoms": receipt["paired_ca_atoms"],
               **({'target_binding_sha256': digest(binding)} if binding is not None else {})})
    return {"frozen": {"path": str(mouse_input), "file_sha256": sha, "pose_sha256": identity["pose_sha256"],
                       "identity": identity, "reference_path": str(mouse_input), "reference_sha256": sha,
                       "reference_identity": identity, "target_chains": list(chains),
                       "binder_chain": target["binder_chain"],
                       "axes_profile": observation_axes_profile(spec["axes_profile"],
                                                                  getattr(adapter, "observation_profile", None)),
                       "target_profile": profile, "design_input": {"path": frozen["path"], "sha256": frozen["file_sha256"]},
                       **({'endpoint_pH': binding['endpoint_pH']} if binding is not None else {}),
                       "initial_pose_receipt": {"path": str(receipt_frozen), "sha256": file_sha256(receipt_frozen)},
                       "superposition": {k: receipt[k] for k in ("human_to_mouse_chain", "paired_ca_atoms", "rmsd_A",
                                                                  "declared_max_rmsd_A", "correspondence_rule")}},
            "identity": request, "key": request_key(request), "family": spec["execution_family"],
            "cap_gpu_h": protocols.attempt_cap_s(adapter, item["protocol_id"], config) / 3600,
            "max_attempts": spec["attempts"]["max_attempts"], "mode": "mouse_advisory_observation",
            "spec_sha256": entry["protocol_spec_sha256"]}


def r_evaluator(receipt: dict, spec_sha256: str) -> dict:
    runtime = receipt.get("runtime_identity")
    if not isinstance(runtime, dict) or {"asset_digest", "environment_sha256", "plugin_source_sha256",
                                         "integration_sha256", "worker_sha256"} - runtime.keys():
        raise ObservationRejected("observation_unavailable", "R qualification lacks the predictor runtime identity")
    return {"revision_sha256": digest({k: runtime[k] for k in ("plugin_source_sha256", "integration_sha256", "worker_sha256")}),
            "weights_sha256": digest({"asset_digest": runtime["asset_digest"]}),
            "settings_sha256": digest({"protocol_spec_sha256": spec_sha256, "environment_sha256": runtime["environment_sha256"]})}


def _r_sample_plan(spec, config):
    """(seeds, models) of an R observation: the campaign protocol configuration, else the frozen spec.

    ``sample_seeds`` (e.g. seeds 0,1,2 in the campaign loop) and
    ``sample_models`` (checkpoint names allowed by the selected predictor protocol) are
    configuration, never constants here; without them the frozen spec seeds and the full
    checkpoint apply.
    """
    from .r_pose import DEFAULT_R_MODELS, R_MODELS
    seeds = config.get("sample_seeds", spec["sample_budget"]["seeds"])
    if (not isinstance(seeds, list) or not seeds
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
            or seeds != list(range(seeds[0], seeds[0] + len(seeds)))):
        raise ObservationRejected("observation_unavailable", "R sample_seeds must be one contiguous nonnegative range")
    allowed_models = spec.get("sample_models", list(R_MODELS))
    models = config.get("sample_models", spec.get("default_sample_models", list(DEFAULT_R_MODELS)))
    if (not isinstance(models, list) or not models or len(set(models)) != len(models)
            or any(m not in allowed_models for m in models)):
        raise ObservationRejected("observation_unavailable", f"R sample_models must be distinct members of {allowed_models}")
    return list(seeds), list(models)


def _canonical_L_pose(adapter, state, row, snapshot):
    """Freeze the AF2 prediction of the molecule's complete canonical L row.

    Only a receipt present in this decision snapshot is used, so a blinded L
    prediction is never read. Absent -> a typed unavailable entry (raw diagnostics vs
    the design pose still run).
    """
    from ..af2_observation import file_sha256
    from ..identity import RecordRef
    complete = [o for o in state["obligations"].values()
                if o.get("source_ref") == row["source_ref"] and o.get("status") == "complete" and o.get("receipt_ref")]
    if not complete:
        return {"status": "unavailable", "reason": "no_complete_canonical_L_for_this_design"}
    obligation = complete[0]
    try:
        L_row = snapshot.resolve(RecordRef(**obligation["receipt_ref"]))
        artifacts = L_row["artifacts"]
        chains = json.loads(artifacts["af2_prediction_chains"])
        source = Path(artifacts["pdb_path"])
        if file_sha256(source) != artifacts["pdb_sha256"]:
            raise ValueError("canonical L prediction changed after its receipt")
        frozen = adapter._freeze(source)
        identity = pose_identity(frozen, target_chains=tuple(chains["target_chains"]),
                                 binder_chain=chains["binder_chain"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:300]}
    return {"status": "frozen", "path": str(frozen), "sha256": file_sha256(frozen),
            "pose_sha256": identity["pose_sha256"], "atom_map_sha256": identity["atom_map_sha256"],
            "result_ref": obligation["receipt_ref"], "evaluation_key": obligation.get("evaluation_key"),
            "target_chains": list(chains["target_chains"]), "binder_chain": chains["binder_chain"]}


def L_pose_reference(canonical_L_pose) -> dict | None:
    """The frozen canonical L prediction the R samples are also compared with is a
    metric reference, so its pose identity enters the R request identity and evaluation keys."""
    if not canonical_L_pose or canonical_L_pose.get("status") != "frozen":
        return None
    return {"pose_sha256": canonical_L_pose["pose_sha256"], "atom_map_sha256": canonical_L_pose["atom_map_sha256"]}


def _full_ecd(adapter, state, batch, row, item, entry, snapshot=None):
    spec = protocols.spec(item["protocol_id"])
    config = entry["config"]
    if spec.get("chain_policy") == "prepared_chain_identity_v1" and config.get("r_pose_policy"):
        raise ObservationRejected("observation_unavailable", "Common R exposes raw diagnostics; target-specific pose support policies are not transferred")
    frozen = row["frozen_input"]
    _verify_frozen(frozen)
    receipt = protocols.runtime_contract(item["protocol_id"], config)
    evaluator = r_evaluator(receipt, entry["protocol_spec_sha256"])
    chain_map = frozen["chain_map"]
    sequences = frozen["identity"]["chain_sequences"]
    # Positional predictor labels (never campaign chain IDs); the campaign -> label map is frozen.
    spec_input, chain_labels = r_sequence_input(adapter.target.chain_ids,
                                                [sequences[s] for s in chain_map["target_chains"]],
                                                sequences[chain_map["binder_chain"]])
    targets, binder_label = chain_labels["target_labels"], chain_labels["binder_label"]
    seeds, models = _r_sample_plan(spec, config)
    # A request may narrow the qualified, frozen sample plan, never expand it.
    if 'sample_seeds' in item or 'sample_models' in item:
        selected_seeds, selected_models = _r_sample_plan(spec, {
            'sample_seeds': item.get('sample_seeds', seeds),
            'sample_models': item.get('sample_models', models)})
        if not set(selected_seeds) <= set(seeds) or not set(selected_models) <= set(models):
            raise ObservationRejected('observation_unavailable', 'Requested samples exceed the frozen sample plan')
        seeds, models = selected_seeds, selected_models
    from .r_pose import DEFAULT_R_MODELS
    canonical_L_pose = (_canonical_L_pose(adapter, state, row, snapshot) if snapshot is not None
                        else {"status": "unavailable", "reason": "no_decision_snapshot"})
    extra = {**({} if models == list(DEFAULT_R_MODELS) else {"sample_models": models}),
             **({"canonical_L_pose": L_pose_reference(canonical_L_pose)} if L_pose_reference(canonical_L_pose)
                else {})}
    runtime = None
    preparation = "sequence_only_query_msa_no_template"
    if spec["execution_family"] == "observation_boltz2":
        from .boltz2 import validate_runtime
        runtime = validate_runtime(receipt.get("predictor_runtime"), spec_input)
        spec_input["msa"] = {"target": runtime["target_msa_sha256"], "binder": "single_sequence"}
        if config.get("r_pose_policy"):
            raise ObservationRejected("observation_unavailable", "Boltz-2 currently exposes raw diagnostics only; ESMFold2 support thresholds cannot be transferred")
        # Identity includes the actual frozen target MSA and runtime, not a server name.
        extra["predictor_runtime"] = runtime
        preparation = "frozen_target_msa_binder_single_sequence_no_template"
    elif spec["execution_family"] == "observation_protenix":
        from .protenix import validate_runtime
        from .backends import runtime_file_sha256
        runtime = validate_runtime(receipt.get("predictor_runtime"), spec_input, models,
                                   protocol_id=item['protocol_id'])
        if config.get("r_pose_policy"):
            raise ObservationRejected("observation_unavailable", "Protenix exposes raw diagnostics; other model support thresholds are not transferred")
        import hashlib
        target_msas = {hashlib.sha256(seq.encode()).hexdigest(): runtime["target_msas"][hashlib.sha256(seq.encode()).hexdigest()]
                       for _, seq in spec_input['chains'][:-1]}
        # The same full-file SHA256, read again only when the MSA file's stat identity changed.
        spec_input['msa'] = {'target_by_sequence': {key: runtime_file_sha256(path) for key, path in target_msas.items()},
                             'binder': 'single_sequence'}
        extra['predictor_runtime'] = runtime
        preparation = 'official_protenix_target_msa_binder_single_sequence_no_template'
    panel = None
    if spec.get('target_input') == 'protocol.target_panel':
        from .target_panel import freeze
        panel = freeze(config.get('target_panel'), spec_input, runtime, models)
        extra['target_panel'] = panel
        preparation = 'same_binder_target_panel_official_protenix_no_templates'
    request = request_identity(
        kind="complex_prediction", protocol_id=item["protocol_id"], protocol_spec_sha256=entry["protocol_spec_sha256"],
        molecule_key=row["molecule_key"], target=adapter.target_profile,
        input_pose={"sequence_input_sha256": digest(spec_input)}, metric_reference=pose_view(frozen["reference_identity"]),
        evaluator=evaluator, seeds=seeds, preparation=preparation, extra=extra or None)
    # The predictor runtime is stored once, in the request identity it is bound to
    # (extra.predictor_runtime); the dispatch payload reads it from there (observations.dispatch).
    return {"frozen": {**frozen, **({'target_panel': panel} if panel is not None else {}),
                       "sequence_input": spec_input, "target_chains": targets, "binder_chain": binder_label,
                       "chain_labels": chain_labels,
                       "design_chain_map": chain_map, "r_evaluator": evaluator, "sample_seeds": seeds,
                       "sample_models": models, "target_profile": adapter.target_profile,
                       "r_pose_policy": config.get("r_pose_policy"), "canonical_L_pose": canonical_L_pose},
            "identity": request, "key": request_key(request), "family": spec["execution_family"],
            "cap_gpu_h": protocols.attempt_cap_s(adapter, item["protocol_id"], config) / 3600,
            "max_attempts": spec["attempts"]["max_attempts"], "mode": "R_full_assembly_advisory_observation",
            "spec_sha256": entry["protocol_spec_sha256"]}


def _linkage(adapter, state, batch, row, item, entry, snapshot):
    from .linkage import read_decomposition
    spec = protocols.spec(item["protocol_id"])
    if not row.get("design_key"):
        raise ObservationRejected("observation_input_invalid", "energy_decomposition needs a Proton final with a design key")
    source = snapshot.resolve(RecordRef(**row["source_ref"]))
    if (source.get('method_family') != 'proton_pottsmpnn_redesign'
            or source.get('bins', {}).get('proton_design_key') != row['design_key']):
        raise ObservationRejected('observation_input_invalid', 'energy_decomposition source is not the matching Proton final')
    artifacts = source.get("artifacts", {})
    try:
        decomposition = read_decomposition(artifacts["proton_receipt"], artifacts["proton_receipt_sha256"],
                                           design_key=row["design_key"],
                                           tolerance=spec["consistency"]["sum_equals_selective_energy_abs_tol"])
    except (OSError, KeyError, ValueError) as exc:
        raise ObservationRejected("observation_input_invalid", f"Decomposition receipt unavailable: {exc}")
    frozen = row["frozen_input"]
    request = request_identity(
        kind="energy_decomposition", protocol_id=item["protocol_id"], protocol_spec_sha256=entry["protocol_spec_sha256"],
        molecule_key=row["molecule_key"], target=adapter.target_profile, input_pose=pose_view(frozen["identity"]),
        metric_reference=pose_view(frozen["reference_identity"]),
        evaluator={"source": "native_proton_arm_receipt", "receipt_sha256": artifacts["proton_receipt_sha256"]},
        seeds=None, preparation="receipt_read_no_execution", extra={"design_key": row["design_key"]})
    return {"frozen": {"design_key": row["design_key"], "proton_receipt": decomposition["receipt"],
                       "path": frozen["path"], "file_sha256": frozen["file_sha256"]},
            "identity": request, "key": request_key(request), "family": None, "cap_gpu_h": 0., "max_attempts": 0,
            "mode": "interface_linkage_receipt_exposure", "spec_sha256": entry["protocol_spec_sha256"],
            "decomposition": decomposition}


def _context_entry(adapter, context, item):
    item = normalize_item(item)
    try:
        groups = protocol_groups(context.get("observation_protocols") or {}, strict=True)
    except ValueError as exc:
        raise ObservationRejected("observation_unavailable", str(exc)) from exc
    views = {protocol_id: rows[0][1] for protocol_id, rows in groups.items()}
    view = views.get(item["protocol_id"])
    if view is None:
        raise ObservationRejected("observation_protocol_unknown", f"Protocol {item['protocol_id']} is not in the decision snapshot")
    if (view.get("kind")) != item["kind"]:
        raise ObservationRejected("observation_unavailable", f"Protocol {item['protocol_id']} is not a {item['kind']} protocol")
    if not protocols.execution_available(view):
        raise ObservationRejected("observation_unavailable", f"Protocol {item['protocol_id']} is unqualified or not executable: "
                                  f"{view.get('unavailable_reason') or 'unqualified'}")
    if item["kind"] == "af2_refold":
        return {**view, "config": protocols.configured(adapter).get(item["protocol_id"], {})}
    try:
        return protocols.require_executable(adapter, item["protocol_id"], item["kind"])
    except protocols.ProtocolUnavailable as exc:
        raise ObservationRejected(exc.code, str(exc))


def _hypothesis_source_ref(adapter, context, snapshot, hypothesis_id, source_hypotheses):
    """Bind the actual supervised card, falling back to a recorded snapshot revision.

    Dispatch uses this saved reference, never a later revision of the same ID.
    ID-only callers can bind a single archived revision. Missing or ambiguous
    provenance remains unknown instead of selecting a later revision.
    """
    from ..candidate_hypotheses import hypothesis_ref, resolve_hypothesis_ref
    sources = {ref.row_sha256: ref for card in source_hypotheses
               if card.hypothesis_id == hypothesis_id
               for ref in [hypothesis_ref(card, archive_id=adapter.origin)]}
    if sources:
        if len(sources) != 1:
            raise ObservationRejected("observation_hypothesis_invalid", "Ambiguous source cards supplied to Supervisor")
        ref = next(iter(sources.values()))
        try:
            resolve_hypothesis_ref(adapter.archive, ref)
        except ValueError as exc:
            raise ObservationRejected("observation_hypothesis_invalid", str(exc)) from exc
        return ref.to_dict()
    refs = [ref for ref in context.get("detail_refs", [])
            if ref.get("kind") == "hypothesis" and ref.get("archive_id") == adapter.origin
            and ref.get("local_id") == hypothesis_id]
    if refs:
        if len(refs) != 1:
            raise ObservationRejected("observation_hypothesis_invalid", "Ambiguous hypothesis source in decision snapshot")
        try:
            ref = RecordRef.from_json(refs[0])
            row = snapshot.resolve(ref)
            if row.get("hypothesis_id") != hypothesis_id:
                raise ValueError("Hypothesis source ID mismatch")
        except ValueError as exc:
            raise ObservationRejected("observation_hypothesis_invalid", str(exc)) from exc
        return ref.to_dict()
    from ..schemas import HypothesisCard
    sources = {}
    for card in adapter.archive.iter_records(HypothesisCard):
        if card.hypothesis_id == hypothesis_id:
            ref = hypothesis_ref(card, archive_id=adapter.origin)
            sources[ref.row_sha256] = ref
    # ID-only requests do not establish which revision was supplied.
    # Preserve unknown provenance without blocking an otherwise valid observation.
    return next(iter(sources.values())).to_dict() if len(sources) == 1 else None


def admit(adapter, state, context, snapshot, action, *, decision_id, cost_lane=None, source_hypotheses=()) -> dict:
    """Admit every item of one ``evaluate_more`` action or raise ObservationRejected (nothing committed).

    ``cost_lane`` overrides the subject batch's lane for new records (automatic
    observations are core-lane work even for a paired pH block's molecule)."""
    batch_id = action["subject_ref"]["local_id"]
    batch = state["batches"].get(batch_id)
    if batch is None:
        raise ObservationRejected("unknown_subject", "Unknown batch")
    if state.get("scientific_stop_requested"):
        raise ObservationRejected("campaign_stopped", "New observations are forbidden after a campaign stop")
    # A per-lease overrun blocks new generation only; observation admission is
    # checked against the real spend by the ledger's ceiling rule (typed resource_ceiling).
    responses = []
    for item in normalize_items(action["observation_requests"]):
        entry = _context_entry(adapter, context, item)
        row = _resolve_input(state, batch, snapshot, item["input_ref"])
        base = {"request_id": item["request_id"], "kind": item["kind"], "protocol_id": item["protocol_id"],
                "molecule_key": row["molecule_key"], "input_ref": item["input_ref"], "role": "advisory_observation",
                "experimental_endpoints": "unmeasured", "strict_or_SU": False}
        if "hypothesis_id" in item:
            base["hypothesis_id"] = item["hypothesis_id"]
            source_ref = _hypothesis_source_ref(
                adapter, context, snapshot, item["hypothesis_id"], source_hypotheses)
            if source_ref is not None:
                base["hypothesis_ref"] = source_ref
        if item["kind"] == "af2_refold":
            prepared = _canonical(adapter, state, batch, row, item, context, decision_id)
            if "obligation_id" in prepared:
                responses.append({**base, **prepared, "role": "canonical_primary_L"})
                continue
        elif item["kind"] == 'mouse_refold':
            prepared = _mouse(adapter, state, batch, row, item, entry)
        elif item["kind"] == "complex_prediction":
            prepared = _full_ecd(adapter, state, batch, row, item, entry, snapshot)
        else:
            prepared = _linkage(adapter, state, batch, row, item, entry, snapshot)
        if prepared["family"] == "observation_af2" and state["evaluator_health"] != "healthy":
            # The AF2 observation shares the canonical evaluator; never queue work it cannot claim.
            raise ObservationRejected("evaluator_unavailable", "AF2 observations require a healthy canonical evaluator",
                                      evaluator_health=state["evaluator_health"])
        prepared["frozen"] = {**prepared["frozen"], "source_ref": row["source_ref"]}
        contract = _barrier_contract(item, entry.get("config") or {})
        request = {"request_id": item["request_id"], "decision_id": decision_id, "input_ref": item["input_ref"]}
        request.update({key: base[key] for key in ("hypothesis_id", "hypothesis_ref") if key in base})
        oid, created = observation_ledger.add(
            state, request_key=prepared["key"], kind=item["kind"], protocol_id=item["protocol_id"],
            protocol_spec_sha256=prepared["spec_sha256"], molecule_key=row["molecule_key"], batch_id=batch_id,
            input_ref=item["input_ref"], frozen=prepared["frozen"], request_identity=prepared["identity"],
            execution_family=prepared["family"], attempt_cap_gpu_h=prepared["cap_gpu_h"],
            max_attempts=prepared["max_attempts"], barrier_contract=contract, alias=_alias(item), request=request,
            cost_lane=cost_lane)
        record = observation_ledger.records(state)[oid]
        if created and prepared["family"] is None:
            payload = write_cpu_receipt(adapter, record, prepared["decomposition"])
            observation_ledger.complete_cpu(state, oid, receipt=payload)
        responses.append({**base, "mode": prepared["mode"], "observation_id": oid, "request_key": prepared["key"],
                          "created": created, "reused": not created, "status": record["status"],
                          "barrier_contract": record["barrier_contract"],
                          "reserved_gpu_h": record["reserved_gpu_h"] if created else 0.,
                          "execution": record["execution_family"] or "controller_cpu_receipt_read"})
    return {"batch_id": batch_id, "observation_requests": responses,
            "created": sum(r["created"] for r in responses), "reused": sum(r["reused"] for r in responses),
            "reserved_gpu_h": sum(r["reserved_gpu_h"] for r in responses),
            "barrier": "advisory observations do not extend the canonical L barrier unless explicit_blocking"}


def write_cpu_receipt(adapter, record, decomposition) -> dict:
    from .. import observations
    from ..af2_observation import file_sha256
    body = {"schema": observations.RECEIPT_SCHEMA, "observation_id": record["observation_id"],
            "request_key": record["request_key"], "kind": record["kind"], "protocol_id": record["protocol_id"],
            "protocol_spec_sha256": record["protocol_spec_sha256"], "molecule_key": record["molecule_key"],
            "status": "complete", "role": "advisory_observation", "strict_or_SU": False,
            "decomposition": decomposition, "experimental_endpoints": dict(observations.EXPERIMENTAL_UNMEASURED),
            "evaluation_keys": [record["request_key"]]}
    path = receipts_dir(adapter) / f"{record['observation_id']}.json"
    if path.exists():
        if json.loads(path.read_text()) != body:
            raise ValueError("Immutable observation receipt changed")
    else:
        atomic_json(path, body)
    return {"path": str(path), "sha256": file_sha256(path), "result_ref": None,
            "evaluation_keys": [record["request_key"]]}


def receipts_dir(adapter) -> Path:
    path = adapter.archive.root / "observations" / "receipts"
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["ITEM_SCHEMA", "MAX_REQUESTS_PER_ACTION", "ObservationRejected", "admit", "advisory_only", "validate_items",
           "r_evaluator", "receipts_dir", "normalize_item", "normalize_items"]
