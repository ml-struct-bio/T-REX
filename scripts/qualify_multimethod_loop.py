"""Actual multi-method provider/dispatch/L/restart qualification on compute nodes.

This operator harness uses the real controller's queue and worker supervision.
It does not promote production capabilities, force a selected method, or count
an available but unexecuted method as integrated. Inputs are content pinned.
"""
import argparse
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import time
import traceback

from trex.af2_observation import file_sha256
from trex.archive import Archive
from trex.campaign.runtime import RuntimePaths, WorkerSlot
from trex.execution.campaign_runtime import capabilities, queue_approved_generation
from trex.execution.scheduler_accounting import SchedulerMeter, pending_counts, read_observations
from trex.execution.tranche_controller import TrancheController
from trex.execution.tranches import drain_complete
from trex.identity import atomic_json
from trex.live_tick import LiveTickConfig, run_live_tick
from trex.schemas import ActionCandidate, TargetConstraint, LaunchDecision, ResultRecord
from scripts.qualify_denovo_loop import with_role_model


def native_domain_contract(family, *, length_range=None, evaluation_config=None):
    """Method-receipt domain for a generator/redesign family: its native-API / Table S8 bounds.

    Counts and settings are never ``required`` (an omitted value runs the official or
    recorded initial default of trex.methods.official_defaults), and the domain is
    widened to contain each official value the S8 bounds omit (e.g. BindCraft accepted
    designs 100; Complexa AF2 reward ensemble). Only an exact-length method's
    ``binder_length`` is required, inside ``length_range``. The output bound
    states the official count. A budget-forced narrowing is a separate recorded decision.
    """
    from trex.capability_registry import default_registry
    from trex.length_policy import EXACT_LENGTH_PARAMETER, request_mode
    from trex.methods.official_defaults import parameters as official
    cap = default_registry().get(family)
    if cap is None:
        raise ValueError("No registered native domain: " + family)
    domain = {}
    for name, rng in cap.allowed_params.items():
        if isinstance(rng, list):
            domain[name] = {"enum": list(rng)}
        else:
            rule = {"minimum": rng[0], "maximum": rng[1]}
            if name in cap.integer_params:
                rule = {"type": "integer", "minimum": int(rng[0]), "maximum": int(rng[1])}
            domain[name] = rule
    for name, row in official(family).items():
        values = [row["official"], row["initial"]]
        rule = domain.get(name)
        if rule is None:
            if isinstance(row["official"], str):
                domain[name] = {"enum": sorted(set(values))}
            else:
                integer = all(type(v) is int for v in values)
                domain[name] = {**({"type": "integer"} if integer else {}),
                                "minimum": min(values), "maximum": max(values)}
        elif "enum" in rule:
            rule["enum"] = rule["enum"] + [v for v in values if v not in rule["enum"]]
        else:
            rule["minimum"] = min([rule["minimum"], *values])
            rule["maximum"] = max([rule["maximum"], *values])
    if request_mode(family) == "exact":
        lo, hi = length_range
        domain[EXACT_LENGTH_PARAMETER] = {"type": "integer", "minimum": lo, "maximum": hi, "required": True}
    if family.startswith("complexa_") or family == "bindcraft2":
        # Beam/search widths and accepted-design goals are not exact output counts.
        from trex.execution.tranches import evaluation_tranche_size
        bound = {"kind": "bounded_initial_tranche",
                 "initial_unique_limit": evaluation_tranche_size(evaluation_config)}
    else:
        parameter = {"pxdesign": "return_topk", "esmfold2_design": "num_designs",
                     "rfdiffusion3": "num_samples", "proteinmpnn_redesign": "num_seq_per_target"}[family]
        row = official(family)[parameter]
        bound = {"kind": "qualified_exact_parameter_bound", "parameter": parameter, "default": row["initial"]}
    return domain, bound


def wave_has_canonical_feedback(batch):
    """The admitted tranche must complete; an unselected native tail may remain."""
    return bool(batch.get("tranche_evaluation_complete") and batch.get("valid_canonical_evaluation_complete", 0) > 0)


def verify_wave_feedback(batches, records):
    """Qualify measured feedback per wave; never require every generator to succeed.

    A zero-eligible launch is covered only by the already archived target-copy
    exclusion. Missing outputs, unknown failures and incomplete L still fail.
    At least one launch in the wave must have actual complete canonical L.
    This applies only to the operator harness, never to production admission/credit.
    """
    details, measured = {}, 0
    for candidate_id, batch in batches.items():
        obligation = batch.get('launch_evaluation_obligation') or {}
        if (not batch.get('tranche_evaluation_complete') or batch.get('incomplete', 0)
                or any(obligation.get(key, 0) for key in (
                    'outstanding_canonical_L', 'shared_outstanding_canonical_L',
                    'terminal_incomplete_canonical_L', 'unresolved_reference_count'))):
            raise ValueError('Native batch has incomplete canonical obligations: ' + candidate_id)
        count = batch.get('valid_canonical_evaluation_complete', 0)
        if count > 0:
            measured += count
            details[candidate_id] = {'status': 'measured_canonical_feedback', 'canonical_count': count}
            continue
        native = [row for row in records if candidate_id in row.parent_ids]
        if (not batch.get('batch_sealed') or batch.get('dispatch_state') != 'closed'
                or batch.get('eligible_final_rows') != 0
                or obligation.get('required_canonical_evaluations') != 0
                or obligation.get('admitted_canonical_evaluations') != 0
                or not native or len({row.result_id for row in native}) != len(native)
                or any(row.exit_status != 'ok'
                       or (row.bins or {}).get('binder_is_target_copy') != '1'
                       or (row.bins or {}).get('artifact_status') != 'skipped_binder_is_target_copy'
                       for row in native)):
            raise ValueError('Native batch has no measured feedback or verified exclusion: ' + candidate_id)
        details[candidate_id] = {'status': 'excluded_by_existing_target_copy_guard',
                                'canonical_count': 0, 'excluded_result_ids': [row.result_id for row in native]}
    if not measured:
        raise ValueError('Native wave has no complete measured canonical feedback')
    return {'canonical_count': measured, 'batches': details,
            'scope': 'Operator qualification only; excluded outputs receive no strict/SU credit'}


def qualification_tick(spec, name, number):
    """Separate continued fixture ticks without changing production tick policy."""
    prefix = spec.get("tick_namespace", "")
    offset = spec.get("tick_number_offset", 0)
    if not isinstance(prefix, str) or type(offset) is not int or offset < 0:
        raise ValueError("Invalid qualification tick namespace/offset")
    return prefix + name, offset + number


def control_work_inventory(state):
    """Fixture diagnostics only; resource/scope feasibility stays with the validator."""
    return {
        "unsealed_batches": sorted(k for k, b in state["batches"].items()
                                   if not b["batch_sealed"] and not b.get("stop_requested")),
        "unsealed_rounds": sorted(k for k, r in state["rounds"].items() if not r["tranche_sealed"]),
        "unclaimed_tail_by_batch": {
            k: len({r["molecule_key"] for r in b["final_rows"]
                    if r["selection"] == "not_selected" and r["molecule_key"] not in state["claims"]})
            for k, b in state["batches"].items()},
        "scope": "work inventory, not exhaustive legal actions or scientific action necessity",
    }


def control_diagnostic(spec, *, control, restart):
    """A scoped follow-up cannot promote a previously failed integration receipt."""
    if spec.get("qualification_stage") != "existing_work_control":
        raise ValueError("Explicit control diagnostic stage required")
    control(1)  # The applied-action/drain/restart checks run inside this callback.
    return {"status": "diagnostic_complete", "scope": "existing_work_control_only",
            "final_restart": restart(), "production_qualified": False}


def verify_completed_restart(adapter, *, target, target_pdb, config):
    """Reopen drained work without redispatch; no production acceptance implied."""
    if not drain_complete(adapter.ledger.barrier()):
        raise ValueError("Restart qualification requires drained admitted L")
    before = adapter.ledger.read()
    reopened = TrancheController(Archive(adapter.archive.root), target=target,
                                target_pdb=target_pdb, config=config)
    if reopened.ledger.read() != before or reopened.evaluation_candidates():
        raise ValueError("Completed obligations changed on restart")
    pending = []
    queue_approved_generation(reopened, pending)
    if pending:
        raise ValueError("Restart would redispatch completed native work")
    if reopened.ledger.read() != before:
        raise ValueError("Restart queue materialization changed the ledger")
    return {"status": "passed", "ledger_revision": before["revision"],
            "batch_count": len(before["batches"]), "pending_count": 0}


def finish_control_qualification(control, *, drain, restart):
    """Keep the action coverage gate; complete any newly admitted L before reopen."""
    if not control["valid"] or control["abstain"] or not control["applied_action_count"]:
        raise ValueError("Typed existing-work control not demonstrated")
    drain()
    return restart()


def active_control_inventory(state, pool, *, now):
    """Require a live native process at its scheduled review, not a fabricated batch."""
    active = []
    for slot in pool:
        if not slot.busy or slot.proc.poll() is not None or slot.cand is None:
            continue
        batch = state['batches'].get(slot.cand.candidate_id)
        if (batch and not batch['batch_sealed'] and not batch.get('stop_requested')
                and now - slot.launched_at >= batch['next_review_after_s']):
            active.append({'candidate_id': slot.cand.candidate_id, 'pid': slot.proc.pid,
                           'launched_at': slot.launched_at, 'observed_at': now,
                           'next_review_after_s': batch['next_review_after_s']})
    return active


def bootstrap_current_evidence(archive, target, *, cfg, wall_limit_s):
    """Capture the actual assembler output at its summary boundary, with no LLM call.

    evidence_only intentionally skips context/snapshot persistence. This scoped
    harness hook changes only the return projection, not facts or model inputs.
    """
    from unittest.mock import patch
    with patch('trex.live_tick.build_evidence_only_summary', side_effect=lambda **kw: kw['evidence']):
        return run_live_tick(archive, target, tick_id='operator_bootstrap_inventory', tick_id_int=0,
            elapsed_wall_h=0., remaining_wall_h=wall_limit_s/3600,
            available_slots_override=1, cfg=cfg, evidence_only=True)


def admit_operator_bootstrap(adapter, spec, *, evidence, now):
    """Explicit fixture authority through ordinary validation/reservation, never a model choice."""
    from trex.campaign_contract import native_parameters
    from trex.execution.campaign_runtime import project
    from trex.execution.control_actions import apply_actions
    from trex.execution.tranches import evaluation_tranche_size
    setup = spec['operator_bootstrap']
    required = {'authority', 'method_family', 'native_parameters', 'native_cap_s'}
    if (adapter.config['mode'] != 'adaptive_qualification'
            or setup.get('authority') != 'operator_qualification_fixture'
            or not required <= set(setup) or set(setup) - required - {'next_review_after_s'}):
        raise ValueError('Explicit bounded operator qualification bootstrap required')
    family = setup['method_family']
    # Two explicit fixtures, not a second generation policy or generic action API.
    active_fixture = spec.get('control_fixture') == 'active_native_v1'
    if active_fixture:
        if (family != 'esmfold2_design' or setup['native_parameters'] !=
                {'num_designs': 4, 'binder_length': spec['binder_length']}):
            raise ValueError('Unreviewed active bootstrap fixture')
    elif family != 'rfdiffusion3' or set(setup['native_parameters']) != {'num_samples'}:
        raise ValueError('Unreviewed bootstrap fixture')
    count = setup['native_parameters'].get('num_samples')
    seconds = setup['native_cap_s']
    if (not active_fixture and (type(count) is not int or not evaluation_tranche_size(adapter.config) < count <= 32)):
        raise ValueError('Bootstrap needs a bounded pool larger than the initial tranche')
    if type(seconds) not in (int, float) or not 0 < seconds <= spec['wall_limit_s']:
        raise ValueError('Bootstrap needs a finite bounded native lease')
    review_after = setup.get('next_review_after_s', 60)
    if type(review_after) not in (int, float) or not 0 < review_after < seconds:
        raise ValueError('Bootstrap review must occur within its native lease')
    context = project(adapter, evidence, slots=1)
    native_parameters(context['capabilities'][family], setup['native_parameters'], family)
    candidate = ActionCandidate('operator_bootstrap_' + family, [], None, family, dict(setup['native_parameters']), intent_contract={'qualification_authority': setup['authority']})
    action = {'request_id': 'operator_bootstrap', 'action': 'continue',
        'snapshot_id': context['snapshot_id'],
        'subject_ref': {'archive_id': context['archive_id'], 'kind': 'candidate', 'local_id': candidate.candidate_id},
        'reason_refs': [context['summary_ref']],
        'reason': 'Operator fixture for actual existing-work control qualification, not an LLM scientific choice',
        'expected_information': 'Real native progress and canonical evidence; later actions remain model-selected',
        'resource_increment': {'gpu_h': seconds/3600, 'lease_expires_at': now+seconds,
                               'next_review_after_s': review_after}}
    launch = LaunchDecision('launch:operator_bootstrap', evidence.tick_id, candidate.candidate_id,
                            "selected", None, system_reason=action['reason'])
    result = apply_actions(adapter, context, [action], [candidate], decision_id='operator_bootstrap',
                           selected_launches=[launch])
    return {'authority': setup['authority'], 'candidate_id': candidate.candidate_id,
            'native_parameters': candidate.config_delta, 'responses': result.responses}


def scheduler_evidence(observations):
    """Concurrent-worker (W>=2) evidence from the controller's own scheduler observations.

    Busy workers per sampled interval follow from its allocated and idle GPU-h
    (gpu_count and free_count over the interval). Zero-length intervals carry no
    information and are skipped; nothing is inferred for unobserved time.
    """
    busy, idle_by_cause = [], {}
    for row in observations.get("all_intervals", []):
        hours = (row["end"] - row["start"]) / 3600
        if hours <= 0:
            continue
        busy.append(round((row["allocated_gpu_h"] - row["idle_gpu_h"]) / hours))
        if row.get("idle_cause") is not None and row["idle_gpu_h"]:
            idle_by_cause[row["idle_cause"]] = idle_by_cause.get(row["idle_cause"], 0.) + row["idle_gpu_h"]
    return {"intervals": len(busy), "max_concurrent_busy_workers": max(busy, default=0),
            "concurrent_workers_observed": max(busy, default=0) >= 2,
            "allocated_observed_gpu_h": observations.get("allocated_observed_gpu_h"),
            "idle_by_cause_gpu_h": idle_by_cause,
            "max_oldest_L_ready_age_s": observations.get("max_oldest_L_ready_age_s"),
            "scope": "sampled harness observations (scheduler_accounting.SchedulerMeter); not SLURM accounting"}


def check_manifest_files(spec):
    source = Path(spec["source_root"])
    for name, sha in spec["source_hashes"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Invalid relative source path")
        if file_sha256(source / rel) != sha:
            raise ValueError("Changed source: " + name)
    for name, sha in spec["input_hashes"].items():
        if file_sha256(Path(name)) != sha:
            raise ValueError("Changed qualification input: " + name)
    if "evaluator_preflight" in spec:
        # Two immutable recorded files can agree with each other while disagreeing
        # with the executable runner. Fail before spending provider/GPU budget.
        report = json.loads(Path(spec["evaluator_preflight"]).read_text())
        config = json.loads(Path(spec["controller_config"]).read_text())
        from trex.execution.tranche_controller import evaluator_profile
        runner = report.get("evaluator_provenance", {}).get("runner_files") or {}
        if not runner or any(Path(name).is_absolute() or ".." in Path(name).parts
                             or not (source / "trex" / name).is_file()
                             or file_sha256(source / "trex" / name) != sha for name, sha in runner.items()):
            raise ValueError("Evaluator preflight differs from current runner source")
        if evaluator_profile(report) != config.get("evaluator_profile"):
            raise ValueError("Evaluator preflight differs from frozen controller identity")


def scoped_role_options(spec, config):
    """New scoped receipts must describe the roles actually called by this harness."""
    from trex.execution.acceptance_scope import required
    if not required(config):
        return None
    from trex.llm.profiles import PROFILES
    profile = PROFILES[spec["llm_profile"]]
    campaign = config["campaign"]
    if (profile.requested_model != spec["llm_model"]
            or profile.as_record()["profile_sha256"] != campaign.get("llm_profile_sha256")
            or spec["provider_timeout_s"] != profile.timeout_s
            or campaign["provider_limits"]["max_output_tokens_per_call"] != profile.max_tokens):
        raise ValueError("Qualification role settings differ from the frozen LLM profile")
    # Assessment remains an independent presentation choice.
    os.environ["TREX_ASSESSMENT_PROFILE"] = campaign.get("assessment_profile", "legacy")
    options = {key: getattr(profile, key) for key in
               ("timeout_s", "max_retries", "max_tokens", "enable_thinking", "effort", "capture_thinking")}
    if profile.provider == "vllm":
        from trex.llm.registry import validate_local_qwen_endpoint
        endpoint = os.environ.get("TREX_VLLM_BASE_URL", "")
        validate_local_qwen_endpoint(endpoint)
        options["base_url"] = endpoint
    return options


def qualification_allocation(spec, allocated_gpus):
    """Keep scientific workers separate from the explicitly reserved local server."""
    from trex.llm.profiles import CAMPAIGN_LLM_PROFILES, get_profile
    if spec.get("llm_profile") not in CAMPAIGN_LLM_PROFILES:
        raise ValueError("Qualification requires an explicit campaign LLM profile")
    profile = get_profile(spec["llm_profile"])
    if spec["llm_model"] != profile.requested_model:
        raise ValueError("Qualification model differs from the selected profile")
    workers = spec["scientific_worker_gpus"]
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError("Qualification requires one or two scientific workers")
    local = profile.provider == "vllm"
    reserved = spec.get("llm_gpu")
    if (local and reserved != str(workers)) or (not local and reserved is not None):
        raise ValueError("Qualification local server must use the non-worker GPU after the workers")
    if int(allocated_gpus) != workers + int(local):
        raise ValueError("Qualification allocation differs from explicit worker and serving counts")
    return workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Slurm compute allocation required")
    spec = json.loads(args.manifest.read_text())
    check_manifest_files(spec)
    stage = spec.get("qualification_stage", "full_integration")
    if stage not in {"full_integration", "existing_work_control", "generation_feedback", "control_acceptance"}:
        raise ValueError("Unknown qualification stage")
    if stage == "existing_work_control" and spec.get("operator_bootstrap"):
        raise ValueError("Control diagnostic must use existing work")
    if stage == "generation_feedback" and spec.get("operator_bootstrap"):
        raise ValueError("Separate generation feedback does not require control bootstrap")
    if spec.get('control_fixture') not in (None, 'active_native_v1'):
        raise ValueError('Unknown control fixture')
    if spec.get('control_fixture') and (stage != 'control_acceptance' or not spec.get('operator_bootstrap')):
        raise ValueError('Active fixture requires explicit control acceptance bootstrap')
    qualification_tick(spec, "preflight", 0)
    root = args.manifest.parent
    gpus = qualification_allocation(spec, os.environ.get("SLURM_GPUS_ON_NODE", "0"))
    config = json.loads(Path(spec["controller_config"]).read_text())
    scoped_roles = scoped_role_options(spec, config)
    if config["mode"] != "adaptive_qualification":
        raise ValueError("Qualification harness cannot authorize production")
    config = {**config, "explicit_adaptive_qualification": True}  # harness-only qualification mode
    target = TargetConstraint(**spec["target_constraint"])
    target_pdb = Path(spec["target_pdb"])
    archive = Archive(root / "archive")
    adapter = TrancheController(archive, target=target, target_pdb=target_pdb, config=config)
    adapter.qualify_evaluator(Path(spec["evaluator_preflight"]))
    caps = capabilities(adapter)
    if len(caps) < 2 or not all(c["executable"] for c in caps.values()):
        raise ValueError("All declared multi-method capabilities must be executable")
    from trex import controller
    controller.TARGET_PDB_PATH = target_pdb
    controller.TARGET_CHAIN_IDS = tuple(target.chain_ids)
    controller.TARGET_RES_COUNT = len(config["target_profile"]["residue_mapping"])
    controller.RUN_SEED = spec["campaign_seed"]
    controller.LENGTHS_PER_TARGET[target.target_id] = (spec["binder_length"],) * 2
    paths = RuntimePaths.from_environment()
    cfg = with_role_model(LiveTickConfig(), spec["llm_model"],
                          base_url=(scoped_roles or {}).get("base_url"))
    limits = config["campaign"]["provider_limits"]
    role = dict(timeout_s=spec["provider_timeout_s"], max_retries=0,
                max_tokens=limits["max_output_tokens_per_call"], capture_thinking=False)
    if scoped_roles is not None:
        role = scoped_roles
    cfg = replace(cfg, available_slots=gpus, worker_wall_gpu_count=gpus,
                  foldseek=replace(cfg.foldseek, binary=str(paths.foldseek_binary or "foldseek")),
                  planner=replace(cfg.planner, **role), supervisor=replace(cfg.supervisor, **role))
    os.environ["TREX_LLM_AUDIT_DIR"] = str(archive.root / "llm_inputs")
    pool = [WorkerSlot(i, str(i)) for i in range(gpus)]
    dispatch = partial(controller._dispatch_candidate_to_gpu, runtime_paths=paths)
    chain_seq, pending, retries, deferred = [0], [], {}, set()
    begun = time.time()
    deadline = begun + spec["wall_limit_s"]
    # Idle-cause accounting: the same SchedulerMeter the controller loop uses,
    # sampled at the same points (LLM waits, reaping, dispatch).
    meter = SchedulerMeter(archive.root, started_at=begun)

    def observe(activity=None):
        meter.observe(pool, barrier=adapter.ledger.barrier(), **pending_counts(pending),
                      queue=adapter.ledger.queue_state(), activity=activity)
    def drain_pending(round_id, *, until_active_review=False):
        while True:
            supervision = controller.supervise_worker_slots(pool, archive=archive, target=target,
                auto_chain_sequence=chain_seq, dependencies=controller._worker_supervision_dependencies(),
                campaign_deadline=deadline)
            if supervision.parse_failures:
                raise ValueError("Worker parse failure; preserve outputs for diagnosis")
            observe()
            adapter.queue_evaluations(pending)
            by_id = {c.candidate_id: c for c in archive.iter_records(ActionCandidate)}
            started = controller._dispatch_pending_to_free_slots(pool, pending, by_id,
                archive=archive, target=target, target_pdb=str(target_pdb), archive_root=archive.root,
                round_id=round_id, dispatch_fn=dispatch, dispatch_retries=retries,
                dispatch_defer_seen=deferred)
            observe()
            if until_active_review:
                active = active_control_inventory(adapter.ledger.read(), pool, now=time.time())
                if active:
                    return active
            if not pending and not any(s.busy for s in pool):
                if until_active_review:
                    raise ValueError('Native fixture finished before active review; coverage unavailable')
                break
            if time.time() >= deadline:
                raise TimeoutError("Qualification allocation deadline reached")
            if pending and not started and not any(s.busy for s in pool):
                raise ValueError("Approved queue cannot dispatch")
            time.sleep(2)

    receipt = {"status": "running", "scope": ("existing_work_control_only" if stage == "existing_work_control"
               else "actual_multimethod_provider_native_L_restart"),
               "production_qualified": False, "experimental_phenotype": "unmeasured",
               "available_methods": sorted(caps), "requested_llm_model": spec["llm_model"],
               "job_id": os.environ["SLURM_JOB_ID"], "ticks": [],
               "source_manifest_sha256": file_sha256(args.manifest)}
    atomic_json(root / "run_result.json", receipt)
    def control_phase(tick_number):
        if spec.get('control_fixture') == 'active_native_v1':
            active = active_control_inventory(adapter.ledger.read(), pool, now=time.time())
            if not active:
                raise ValueError('No live native work at control input boundary')
            receipt['active_native_at_control'] = active
            receipt['pre_control_restart'] = {'status': 'not_applicable', 'reason': 'native work running'}
        else:
            receipt["pre_control_restart"] = verify_completed_restart(
                adapter, target=target, target_pdb=target_pdb, config=config)
        receipt["control_work_inventory"] = control_work_inventory(adapter.ledger.read())
        atomic_json(root / "run_result.json", receipt)
        observe("awaiting_llm")
        control_id, control_number = qualification_tick(spec, "multi_control", tick_number)
        control = run_live_tick(archive, target, tick_id=control_id, tick_id_int=control_number,
            elapsed_wall_h=(time.time()-begun)/3600, remaining_wall_h=max(0., (deadline-time.time())/3600),
            available_slots_override=0, cfg=cfg, control_review_only=True)
        receipt["control"] = control
        receipt["post_control_restart"] = finish_control_qualification(
            control, drain=lambda: drain_pending(tick_number),
            restart=lambda: verify_completed_restart(
                adapter, target=target, target_pdb=target_pdb, config=config))
        atomic_json(root / "run_result.json", receipt)

    try:
        if spec.get('operator_bootstrap'):
            evidence = bootstrap_current_evidence(archive, target, cfg=cfg, wall_limit_s=spec['wall_limit_s'])
            receipt['operator_bootstrap'] = admit_operator_bootstrap(adapter, spec, evidence=evidence, now=time.time())
            queue_approved_generation(adapter, pending)
            active_fixture = spec.get('control_fixture') == 'active_native_v1'
            drain_pending(0, until_active_review=active_fixture)
            bootstrap_id = receipt['operator_bootstrap']['candidate_id']
            inventory = control_work_inventory(adapter.ledger.read())
            receipt['operator_bootstrap']['at_control_boundary'] = adapter.ledger.summary()
            if not active_fixture and not inventory['unclaimed_tail_by_batch'].get(bootstrap_id):
                raise ValueError('Bootstrap produced no real unclaimed tail; control fixture incomplete')
            control_phase(1)
        if stage == "control_acceptance":
            if scoped_roles is None:
                raise ValueError("Component acceptance requires frozen model and role profiles")
            if not spec.get('operator_bootstrap'):
                control_phase(1)
            receipt.update(status="passed", scope="existing_work_control_only",
                           acceptance_component="existing_work_control",
                           final_restart=verify_completed_restart(
                               adapter, target=target, target_pdb=target_pdb, config=config))
            from trex.execution.acceptance_scope import evidence, KINDS
            receipt.update(evidence(archive.root / "tranche_controller_config.json",
                                    Path(spec["source_root"]), KINDS))
            return  # Component alone never qualifies de_novo_feedback.
        if stage == "existing_work_control":
            receipt.update(control_diagnostic(spec, control=control_phase,
                restart=lambda: verify_completed_restart(
                    adapter, target=target, target_pdb=target_pdb, config=config)))
            return  # No full-integration acceptance kinds are emitted.
        for round_index in range(2):
            if not drain_complete(adapter.ledger.barrier()):
                raise ValueError("Undrained L before new planning")
            before_ids = set(adapter.ledger.read()["batches"])
            observe("awaiting_llm")
            role_id, role_number = qualification_tick(spec, f"multi{round_index+1:03d}",
                round_index+2 if spec.get('operator_bootstrap') else round_index+1)
            tick = run_live_tick(archive, target, tick_id=role_id, tick_id_int=role_number,
                elapsed_wall_h=(time.time()-begun)/3600,
                remaining_wall_h=max(0., (deadline-time.time())/3600),
                available_slots_override=gpus, cfg=cfg)
            receipt["ticks"].append(tick)
            atomic_json(root / "run_result.json", receipt)
            queue_approved_generation(adapter, pending)
            observe()
            new_ids = set(adapter.ledger.read()["batches"]) - before_ids
            if not new_ids:
                raise ValueError("No next native action authorized; integration remains incomplete")
            drain_pending(round_index+1)
            summary = adapter.ledger.summary()
            if not drain_complete(adapter.ledger.barrier()):
                raise ValueError("Native wave did not drain mandatory L")
            feedback = verify_wave_feedback(
                {cid: summary['batches'][cid] for cid in new_ids},
                list(archive.iter_records(ResultRecord)))
            receipt.setdefault("waves", []).append({"native_ids": sorted(new_ids), "ledger": summary,
                                                    "feedback_audit": feedback})
            atomic_json(root / "run_result.json", receipt)
        if stage == "full_integration" and not spec.get('operator_bootstrap'):
            control_phase(3)
        receipt['final_restart'] = verify_completed_restart(
            adapter, target=target, target_pdb=target_pdb, config=config)
        before = adapter.ledger.read()
        executed = sorted({b["method_family"] for b in before["batches"].values()})
        receipt.update(executed_methods=executed, controller_reopened=True,
                       ledger=adapter.ledger.summary())
        if len(executed) < 2:
            raise ValueError("Only one method executed; multi-method coverage remains incomplete")
        receipt["status"] = "passed"
        if stage == "generation_feedback":
            if scoped_roles is None:
                raise ValueError("Component acceptance requires frozen model and role profiles")
            receipt.update(scope="generation_feedback_only", acceptance_component="generation_feedback")
        if scoped_roles is not None:
            from trex.execution.acceptance_scope import evidence, KINDS
            receipt.update(evidence(archive.root / "tranche_controller_config.json",
                                    Path(spec["source_root"]), KINDS))
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
    finally:
        # Own children only. Never leave native processes behind on a failed qualification.
        from trex.backends.process_management import terminate_process_group
        for slot in pool:
            if slot.busy:
                if slot.proc.poll() is None:
                    terminate_process_group(slot.proc)
                try:
                    controller._parse_and_archive_slot(slot, rc=slot.proc.returncode or -1,
                        archive=archive, target=target, chain_seq_ref=chain_seq,
                        elapsed_gpu_h=(time.time()-slot.launched_at)/3600)
                except Exception as cleanup:
                    receipt.setdefault("cleanup_errors", []).append(str(cleanup))
                slot.free()
        try:
            observe()
            receipt["scheduler"] = scheduler_evidence(read_observations(archive.root))
        except Exception as accounting:  # evidence only; never masks the qualification outcome
            receipt.setdefault("cleanup_errors", []).append(f"scheduler accounting: {accounting}")
        receipt.update(allocation_elapsed_GPU_h=gpus*(time.time()-begun)/3600,
                       allocation_cost_scope="controller_phase_only_preflight_reported_separately")
        atomic_json(root / "run_result.json", receipt)


if __name__ == "__main__":
    main()
