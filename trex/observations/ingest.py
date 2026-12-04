"""Verified ingestion of observation worker outputs (called before archive append).

The authoritative frozen inputs are the ledger record's, not the candidate's or
the worker's. A verified output becomes (a) an immutable
``trex.observation-receipt.v1`` with exact evaluation keys and (b) one advisory
ResultRecord whose metric names can never be read as canonical strict/SU fields.
Any failure yields an ``incomplete`` advisory row with the reason; nothing is
promoted, and the ledger attempt is settled from the archived row only.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import observations
from ..af2_observation import file_sha256, verify_observation
from ..identity import RecordRef, StorageWriteError, atomic_json, digest, require_digest, storage_write
from ..schemas import ResultRecord, to_jsonable
from . import ledger as observation_ledger
from . import protocols, r_pose
from .identity import af2_evaluation_key, r_evaluation_key

METRIC_PREFIX = {'mouse_refold': "mouse_", "af2_refold": "advisory_", "complex_prediction": "R_",
                 # Tau calibration evaluator-seed repeats (trex.proton.tau_calibration).
                 "ph_calibration_L": "calibration_"}


def _write_receipt(adapter, body: dict) -> dict:
    from .requests import receipts_dir
    # Controller storage; a failed write is retried, not an incomplete row.
    with storage_write("observation receipt"):
        path = receipts_dir(adapter) / f"{body['observation_id']}__a{body['attempt']}.json"
        if path.exists():
            if json.loads(path.read_text()) != body:
                raise ValueError("Immutable observation receipt changed")
        else:
            atomic_json(path, body)
        return {"path": str(path), "sha256": file_sha256(path)}


def _base(record, attempt):
    # A common structural observation does not declare campaign-specific endpoints.
    # Selected goals belong to the campaign context; no assay is measured here.
    spec = protocols.bundle()["protocols"].get(record["protocol_id"], {})
    # An alternate-pose (canonical_L) record has no bundle spec; its campaign profile is the
    # frozen canonical axes profile, so a structural campaign's receipt declares no such endpoints either.
    profile = spec.get("campaign_observation_profile") or (
        (record.get("frozen_input") or {}).get("axes_profile") if record["kind"] == "af2_refold" else None)
    from ..campaign_profiles import STRUCTURAL_PROFILES
    endpoints = ({} if profile in STRUCTURAL_PROFILES else dict(observations.EXPERIMENTAL_UNMEASURED))
    return {"schema": observations.RECEIPT_SCHEMA, "observation_id": record["observation_id"], "attempt": attempt,
            "request_key": record["request_key"], "request_identity_sha256": record["request_identity_sha256"],
            "kind": record["kind"], "protocol_id": record["protocol_id"],
            "protocol_spec_sha256": record["protocol_spec_sha256"], "molecule_key": record["molecule_key"],
            "input_ref": record["input_ref"], "role": "advisory_observation", "strict_or_SU": False,
            "canonical_primary": False, "experimental_endpoints": endpoints}


def _af2(adapter, record, attempt, row):
    report_path = Path(row.artifacts["af2_report_path"])
    # The report our runner wrote and the frozen input are controller
    # storage; a transient error is retried (annotate re-raises it), a missing file stays incomplete.
    with storage_write("AF2 observation report read"):
        report_sha256 = file_sha256(report_path)
        if report_sha256 != row.artifacts["af2_report_sha256"]:
            raise ValueError("AF2 observation report changed after parsing")
        report = json.loads(report_path.read_text())
    axes = verify_observation(report, report_path.parent)
    frozen = record["frozen_input"]
    seed = frozen.get("evaluator_seed", 0)
    if report["execution_input"].get("seed") != seed:
        raise ValueError("AF2 observation used another evaluator seed than its frozen request")
    # Same evaluator profile, AF2 scoring protocol and axes profile; only a frozen calibration
    # repeat may differ from the canonical seed 0, and only in the seed.
    # A tau calibration repeat under the drawing rule ran the model of its member's canonical L.
    model = frozen.get("af2_model")
    adapter._verify_evaluator(report if seed == 0 else
                              {**report, "execution_input": {**report["execution_input"], "seed": 0}},
                              **({"expected_model": model} if model is not None else {}))
    audit = report["metric_audit"]
    with storage_write("frozen input read"):
        if (report["execution_input"]["input_sha256"] != frozen["file_sha256"]
                or audit["metric_reference_sha256"] != frozen["reference_sha256"]
                or file_sha256(Path(report["input_pdb"])) != frozen["file_sha256"]):
            raise ValueError("AF2 observation belongs to a different frozen input/reference")
    key = af2_evaluation_key(molecule_key=record["molecule_key"], target=frozen["target_profile"],
                             input_pose_sha256=frozen["pose_sha256"], audit=audit,
                             reference_pose_sha256=frozen["reference_identity"]["pose_sha256"], evaluator=adapter.evaluator,
                             seed=seed, evaluation_policy_sha256=report['execution_input'].get('evaluation_policy_sha256'))
    native = report.get("native_metrics", {})
    metrics = {"pLDDT": axes["plddt"] * 100.0, "iPAE": axes["i_pae"],
               "RMSD_A" if record["kind"] == 'mouse_refold' else "binder_scRMSD": axes["binder_scrmsd_ca"]}
    if native.get("binder_scrmsd_ca") is not None:
        metrics["target_frame_RMSD_A"] = float(native["binder_scrmsd_ca"])
    if report["metrics"].get("iptm") is not None:
        metrics["ipTM"] = float(report["metrics"]["iptm"])
    body = {**_base(record, attempt), "status": "complete", "evaluation_keys": [key],
            "axes_profile": frozen["axes_profile"], "target_profile": frozen["target_profile"],
            "metrics": metrics, "metric_units": {"pLDDT": "0-100", "iPAE": "normalized /31", "RMSD_A": "Angstrom"},
            "rmsd_definition": audit.get("rmsd_definition"), "report": {"path": str(report_path), "sha256": report_sha256},
            "input": {k: frozen.get(k) for k in ("path", "file_sha256", "reference_path", "reference_sha256",
                                                 "pose_sha256", "design_input", "initial_pose_receipt", "superposition")}}
    if record["kind"] == 'mouse_refold':
        body.update(endpoint_pH=frozen.get('endpoint_pH', 7.4), cross_reactivity="unmeasured",
                    interpretation=("Same-sequence mouse-target prediction; not a cross-reactivity or binding result."
                                    if 'endpoint_pH' in frozen else
                                    "Same-sequence mouse-trimer prediction; not a cross-reactivity or binding result."))
    elif record["kind"] == "ph_calibration_L":
        body.update(evaluator_seed=seed, calibration=record.get("calibration"),
                    interpretation=("Evaluator-seed repeat of an identical canonical L input for the tau calibration "
                                    "panel (sigma_eval/Delta_redesign); advisory, never strict/SU, never replaces "
                                    "the seed-0 canonical L."))
    else:
        body["interpretation"] = "Alternate pose under the canonical protocol; never replaces the canonical primary L."
    return body, metrics


def r_policy(record):
    """(profile or None, qualified) for the configured R pose policy; unqualified by default."""
    policy = (record["frozen_input"] or {}).get("r_pose_policy")
    if not policy:
        return None, False
    profile = protocols.r_pose_profile(policy["profile_id"])
    qualified = False
    spec = policy.get("qualification")
    if spec:
        try:
            # The qualification receipt follows the one rule; a transient read is
            # retried (StorageWriteError), never an unqualified policy. A missing one stays unqualified.
            with storage_write("R pose policy qualification read"):
                if file_sha256(Path(spec["path"])) != spec["sha256"]:
                    raise ValueError("changed")
                value = json.loads(Path(spec["path"]).read_text())
            qualified = (value.get("schema") == "trex.r-pose-policy-qualification.v1"
                         and value.get("r_pose_policy_id") == policy["profile_id"]
                         and value.get("profile_sha256") == digest(profile) and value.get("status") == "qualified")
        except StorageWriteError:
            raise
        except (OSError, ValueError, KeyError):
            qualified = False
    return profile, qualified


def _l_pose_diagnostics(frozen, prediction, campaign, binder_chain, seq_view, contact,
                        chain_policy="prepared_chain_identity_v1"):
    """The same raw pose diagnostics against the frozen canonical L (AF2) prediction, when one was frozen."""
    pose = frozen.get("canonical_L_pose") or {}
    if not pose.get("path"):
        return None
    try:
        # The frozen pose (and the prediction) follow the one rule; a transient read
        # is retried, never a recorded "invalid" diagnostic. A missing file stays invalid.
        with storage_write("frozen canonical L pose read"):
            if file_sha256(Path(pose["path"])) != pose["sha256"]:
                raise ValueError("Frozen canonical L pose changed")
            value = r_pose.sample_diagnostics(
                prediction=prediction, reference=Path(pose["path"]), campaign=campaign, prediction_binder=binder_chain,
                reference_map=dict(zip(campaign, pose["target_chains"])), reference_binder=pose["binder_chain"],
                sequences=seq_view, contact_A=contact["heavy_atom_contact_A"],
                interface_A=contact["interface_residue_A"], chain_policy=chain_policy)
    except StorageWriteError:
        raise
    except (OSError, KeyError, ValueError, TypeError) as exc:
        return {"mapping_status": "invalid", "reason": f"{type(exc).__name__}: {exc}"[:300]}
    return {k: value.get(k) for k in ("mapping_status", "binder_ca_rmsd_after_target_fit_A", "target_ca_rmsd_A",
                                      "contact_recovery", "design_agreement_DockQ", "ca8_jaccard",
                                      "predicted_contact_count", "design_contact_pairs")}


def _r(adapter, record, attempt, row):
    from ..methods.contracts import inside
    frozen = record["frozen_input"]
    spec = protocols.spec(record["protocol_id"])
    directory = Path(row.artifacts["output_dir"])
    samples_meta = json.loads(row.artifacts["samples"])
    seeds = list(frozen["sample_seeds"])
    models = list(frozen.get("sample_models") or r_pose.DEFAULT_R_MODELS)
    reference = Path(frozen["reference_path"])
    with storage_write("frozen input read"):  # Retried, as _af2's frozen input
        reference_sha256 = file_sha256(reference)
    if reference_sha256 != frozen["reference_sha256"]:
        raise ValueError("Frozen R pose reference changed")
    sequence_spec = frozen["sequence_input"]
    sequences = {label: seq for label, seq in sequence_spec["chains"]}
    campaign = list(frozen["target_chains"])
    seq_view = {**{c: sequences[c] for c in campaign}, "binder": sequences[frozen["binder_chain"]]}
    reference_map = dict(zip(campaign, frozen["design_chain_map"]["target_chains"]))
    profile, qualified = r_policy(record)
    support_rule = profile is not None and profile.get("rule") == r_pose.SUPPORT_RULE
    contact = spec["contact_definition"]
    from .requests import L_pose_reference
    L_reference = L_pose_reference(frozen.get("canonical_L_pose"))
    samples, keys = [], []
    from itertools import product
    samples_per_seed = spec.get('samples_per_seed', 1)
    for model in models:
        # The R evaluator identity is the full checkpoint's; another checkpoint is a distinct evaluator.
        evaluator = (frozen["r_evaluator"] if model == r_pose.DEFAULT_R_MODELS[0]
                     else {**frozen["r_evaluator"], "checkpoint": model})
        for seed, native_index in product(seeds, range(samples_per_seed)):
            meta = next((m for m in samples_meta if m.get("seed") == seed
                         and (m.get("model") or r_pose.DEFAULT_R_MODELS[0]) == model
                         and m.get('native_sample_index', 0) == native_index), None)
            if meta is None:
                samples.append({"seed": seed, "model": model, "mapping_status": "missing_sample",
                                "label": "invalid/mapping_incomplete",
                                **({'native_sample_index': native_index} if samples_per_seed > 1 else {})})
                continue
            prediction = None
            try:
                # These reads (the frozen reference with the sample's own files)
                # follow the one rule: a transient error is retried, never an invalid sample.
                with storage_write("R sample read"):
                    with np.load(inside(directory, meta["confidence"]), allow_pickle=False) as arrays:
                        confidence = {k: arrays[k] for k in arrays.files}
                    assessment = json.loads(inside(directory, meta["assessment"]).read_text())
                    metrics = assessment["metrics"]
                    metric_prefix = spec.get("native_metric_prefix", "esmfold2_r_multichain")
                    confidence["iptm"] = metrics.get(metric_prefix + "_iptm")
                    confidence["ptm"] = metrics.get(metric_prefix + "_ptm")
                    confidence["predictor"] = model
                    prediction = inside(directory, meta["pdb"])
                    diagnostics = r_pose.sample_diagnostics(
                        prediction=prediction, reference=reference, campaign=campaign,
                        prediction_binder=frozen["binder_chain"], reference_map=reference_map,
                        reference_binder=frozen["design_chain_map"]["binder_chain"], sequences=seq_view,
                        confidence=confidence, contact_A=contact["heavy_atom_contact_A"],
                        interface_A=contact["interface_residue_A"],
                        chain_policy=spec.get("chain_policy", "prepared_chain_identity_v1"))
                if (samples_per_seed > 1 and diagnostics['mapping_status'] == 'complete'
                        and spec['execution_family'] == 'observation_protenix'):
                    summary = assessment['native_summary']
                    binder_index = len(campaign)
                    diagnostics.update(native_ranking_score=summary['ranking_score'], native_has_clash=summary['has_clash'])
                    for key in ('chain_iptm', 'chain_ptm', 'chain_plddt', 'chain_gpde'):
                        if key in summary:
                            name = {'chain_plddt': 'plddt_fraction', 'chain_gpde': 'gpde_A'}.get(key, key.removeprefix('chain_'))
                            diagnostics['native_binder_' + name] = summary[key][binder_index]
                    if 'chain_pair_iptm' in summary:
                        diagnostics['native_binder_target_pair_iptm'] = {
                            chain: summary['chain_pair_iptm'][binder_index][i] for i, chain in enumerate(campaign)}
            except StorageWriteError:
                raise
            except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:  # one invalid sample, never the whole observation
                diagnostics = {"mapping_status": "invalid", "reason": f"{type(exc).__name__}: {exc}"[:300]}
            diagnostics["seed"] = seed
            diagnostics["model"] = model
            if samples_per_seed > 1:
                diagnostics['native_sample_index'] = native_index
            diagnostics["label"] = r_pose.label(diagnostics, profile)
            diagnostics["files"] = meta["files"]
            if prediction is not None and diagnostics["mapping_status"] == "complete":
                versus_L = _l_pose_diagnostics(frozen, prediction, campaign, frozen["binder_chain"], seq_view, contact,
                                              chain_policy=spec.get("chain_policy", "prepared_chain_identity_v1"))
                if versus_L is not None:
                    diagnostics["vs_canonical_pose"] = versus_L
            if support_rule:
                verdict, values = r_pose.support_verdict(diagnostics, profile["models"][model])
                diagnostics.update(support_verdict=verdict, support_values=values)
            samples.append(diagnostics)
            keys.append(r_evaluation_key(molecule_key=record["molecule_key"], target=frozen["target_profile"],
                                         sequence_spec=sequence_spec, reference=frozen["reference_identity"],
                                         evaluator=({**evaluator, 'native_sample_index': native_index}
                                                    if samples_per_seed > 1 else evaluator),
                                         seed=seed, canonical_L_pose=L_reference))
    # R_support keeps its definition (the protocol's primary model) when that model was planned;
    # otherwise the first planned model's samples, never zero samples of an unplanned model.
    summary = r_pose.planned_model_aggregate(samples, models, spec.get("primary_model", r_pose.DEFAULT_R_MODELS[0]),
                                             len(seeds) * samples_per_seed, profile, qualified=qualified)
    # A published sample that fails mapping/validation is an
    # invalid sample -> the observation completes with an inconclusive category
    # (all planned samples recorded). Only seeds the worker never published leave
    # the observation incomplete (an execution failure, classified from the worker).
    missing = [(f"{s['model']}:{s['seed']}:{s['native_sample_index']}" if samples_per_seed > 1
                else s["seed"] if len(models) == 1 else f"{s['model']}:{s['seed']}")
               for s in samples if s.get("mapping_status") == "missing_sample"]
    with storage_write("method launch read"):  # The frozen launch file, retried
        launch_sha256 = file_sha256(Path(row.artifacts["method_launch"]))
    body = {**_base(record, attempt), "status": "incomplete" if missing else "complete",
            "evaluation_keys": keys, "samples": samples, "aggregate": summary,
            "pose_support": summary["pose_support"], "pose_profile": None if profile is None else {
                "id": frozen["r_pose_policy"]["profile_id"], "sha256": digest(profile), "qualified": qualified},
            "r_pose_policy_id": frozen["r_pose_policy"]["profile_id"] if qualified else None,
            "reference": {"path": str(reference), "sha256": frozen["reference_sha256"],
                          "pose_sha256": frozen["reference_identity"]["pose_sha256"]},
            "evaluator": frozen["r_evaluator"], "sequence_input": sequence_spec,
            "method_launch": {"path": row.artifacts["method_launch"], "sha256": launch_sha256},
            "interpretation": "Advisory R pose agreement with the frozen design pose; not binding, pH or L evidence."}
    if models != list(r_pose.DEFAULT_R_MODELS):
        body["sample_models"] = models
    if spec['execution_family'] == 'observation_protenix':
        body['native_confidence_definition'] = (
            'Official Protenix summary: binder chain_iptm averages its chain-pair ipTM; chain_ptm is binder-only pTM; '
            'chain_pair_iptm recomputes ipTM on each chain pair. Native chain_plddt is an atom-mean fraction; '
            'derived binder_plddt is residue-mean percent. GPDE is in Angstrom. Global ipTM/pTM remain separate. '
            'Five confidence-ranked poses are one molecule/seed ensemble, not five binders or independent model votes.')
    if frozen.get("canonical_L_pose") is not None:
        body["canonical_L_pose"] = {k: frozen["canonical_L_pose"].get(k) for k in (
            "status", "reason", "path", "sha256", "pose_sha256", "atom_map_sha256", "result_ref", "evaluation_key")}
    invalid = [{"model": s["model"], "seed": s["seed"], "reason": s.get("reason") or s["mapping_status"]}
               for s in samples if s.get("mapping_status") != "complete"]
    if invalid:
        body["invalid_samples"] = invalid
    if support_rule:
        body["support"] = r_pose.support_summary(samples, profile, frozen["r_pose_policy"])
    if missing:
        body["incomplete_reason"] = f"missing_samples: worker published no output for seeds {missing}"
    metrics = {"complete_samples": float(sum(s.get("mapping_status") == "complete" for s in samples)),
               "planned_samples": float(len(seeds) * len(models) * samples_per_seed)}
    return body, metrics


def annotate(adapter, record_row: ResultRecord, candidate, output_dir) -> ResultRecord:
    """Observation branch of TrancheController.annotate_result."""
    oid = candidate.config_delta["observation_id"]
    native = record_row.bins.get("observation_id") == oid
    bins = {**record_row.bins, "archive_id": adapter.origin, "observation_id": oid, "role": "advisory_observation",
            "canonical_primary": "false", "strict_or_SU": "false", "experimental_endpoints": "unmeasured",
            "observation_native_output": "present" if native else "absent"}
    try:
        state = adapter.ledger.read()
        record = observation_ledger.records(state)[oid]
        attempt = candidate.config_delta["attempt"]
        if record["execution_family"] != candidate.method_family or record_row.bins.get("observation_id") != oid:
            raise ValueError("Observation row/candidate/ledger mismatch")
        if record_row.bins.get("evaluation_status") not in {"native_complete", "native_partial"}:
            raise ValueError("Worker parser did not establish a native observation")
        if record["frozen_input"].get('target_panel'):
            from .target_panel import ingest as ingest_panel
            body, metrics = ingest_panel(adapter, record, attempt, record_row)
        elif record["kind"] == "complex_prediction":
            body, metrics = _r(adapter, record, attempt, record_row)
        else:
            body, metrics = _af2(adapter, record, attempt, record_row)
        receipt = _write_receipt(adapter, body)
        prefix = METRIC_PREFIX[record["kind"]]
        bins.update(evaluation_status=body["status"], observation_kind=record["kind"], protocol_id=record["protocol_id"],
                    molecule_key=record["molecule_key"], request_key=record["request_key"],
                    evaluation_keys=json.dumps(body["evaluation_keys"]))
        if record["kind"] == "complex_prediction":
            bins.update(pose_support=body["pose_support"], pose_label=str(body["aggregate"]["raw_label"]),
                        prediction_samples_consistent=str(body["aggregate"]["samples_consistent"]).lower())
        if body.get("incomplete_reason"):
            bins.update(observation_incomplete_reason=body["incomplete_reason"][:500],
                        observation_failure_stage=("target_state_failure" if body.get("state_failures") else "missing_samples"))
        if record["kind"] == 'mouse_refold':
            bins.update(endpoint_pH=str(body['endpoint_pH']), mouse_binding="unmeasured")
        return replace(record_row, bins=bins, metrics={prefix + k: v for k, v in metrics.items()},
                       artifacts={**record_row.artifacts, "observation_receipt": receipt["path"],
                                  "observation_receipt_sha256": receipt["sha256"]})
    except StorageWriteError:
        raise  # Retried, never archived as an incomplete observation
    except (OSError, ValueError, KeyError, TypeError) as exc:
        bins.update(evaluation_status="incomplete", observation_error=f"{type(exc).__name__}: {exc}"[:500])
        return replace(record_row, bins=bins, metrics={"unverified_" + k: v for k, v in record_row.metrics.items()})


def settle(adapter, slot, *, cumulative_gpu_h, final):
    """Observation branch of TrancheController.settle: finish from the archived row only."""
    from .evaluation import EvaluationFailure, classify_evaluation_failure
    if not final:
        return
    candidate = slot.cand
    oid = candidate.config_delta["observation_id"]
    state = adapter.ledger.read()
    record = observation_ledger.records(state)[oid]
    index = candidate.config_delta["attempt"] - 1
    if index < 0 or index >= len(record["attempts"]):
        raise ValueError("No admitted observation attempt matches this worker")
    attempt = record["attempts"][index]
    if attempt.get("finish_sha256"):
        if abs(cumulative_gpu_h - attempt["charged_gpu_h"]) > 1e-10:
            raise ValueError("Terminal observation replay changed measured cost")
        return
    if index != len(record["attempts"]) - 1:
        raise ValueError("Stale worker cannot settle a newer observation attempt")
    receipt, reason, failure_class, partial_receipt = None, None, None, None
    panel_failures = {}
    try:
        # The archive and our own receipt are controller storage; an
        # I/O error is retried, never a failed observation attempt.
        with storage_write("archive read result_records.jsonl"):
            rows = [r for r in adapter.archive.iter_records(ResultRecord)
                    if candidate.candidate_id in r.parent_ids and r.bins.get("observation_id") == oid]
        complete = [r for r in rows if r.bins.get("evaluation_status") == "complete"]
        if len(complete) != 1:
            native = [r for r in rows if r.bins.get("observation_native_output") == "present"]
            if record.get("protocol_id") == "protenix_target_comparison" and len(native) == 1:
                partial = native[0]
                if partial.artifacts.get("observation_receipt"):
                    path = Path(partial.artifacts["observation_receipt"])
                    with storage_write("partial target-panel receipt read"):
                        if file_sha256(path) != partial.artifacts["observation_receipt_sha256"]:
                            raise EvaluationFailure("receipt", "Partial target-panel receipt changed")
                        body = json.loads(path.read_text())
                    if (body.get("status") == "incomplete" and body.get("target_panel")
                            and body.get("observation_id") == oid and body.get("attempt") == index + 1):
                        panel_failures = body.get("state_failures", {})
                        partial_receipt = {"path": str(path), "sha256": partial.artifacts["observation_receipt_sha256"],
                            "result_ref": RecordRef(adapter.origin, "result", partial.result_id,
                                                    digest(to_jsonable(partial))).to_dict(),
                            "evaluation_keys": body["evaluation_keys"]}
            detail = next((r.bins.get("observation_error") or r.bins.get("observation_incomplete_reason")
                           for r in native if r.bins.get("observation_error") or r.bins.get("observation_incomplete_reason")),
                          None)
            unpublished = any(r.bins.get("observation_failure_stage") in {"missing_samples", "target_state_failure"} for r in native)
            # No parsed native output, or planned samples the worker never published:
            # classify from the worker process/log (transient classes retry once).
            failure = EvaluationFailure("missing_receipt" if not native or unpublished else "receipt",
                                        detail or "Missing unique complete observation row")
            if panel_failures:
                from .target_panel import failed_attempt_class
                category = failed_attempt_class(panel_failures, classify_evaluation_failure(slot, failure))
                raise EvaluationFailure(category, str(failure))
            raise failure
        row = complete[0]
        path = Path(row.artifacts["observation_receipt"])
        with storage_write("observation receipt read"):
            if file_sha256(path) != row.artifacts["observation_receipt_sha256"]:
                raise EvaluationFailure("receipt", "Observation receipt changed")
            body = json.loads(path.read_text())
        receipt = {"path": str(path), "sha256": row.artifacts["observation_receipt_sha256"],
                   "result_ref": RecordRef(adapter.origin, "result", row.result_id, digest(to_jsonable(row))).to_dict(),
                   "evaluation_keys": body["evaluation_keys"]}
        for key in receipt["evaluation_keys"]:
            require_digest(key)
    except StorageWriteError:
        raise  # The attempt stays unsettled; the settlement is retried
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        failure_class = classify_evaluation_failure(slot, exc)
        receipt = None
    observation_ledger.finish(adapter.ledger, oid, token=attempt["token"], cumulative_gpu_h=cumulative_gpu_h,
                              receipt=receipt, failure_reason=reason,
                              **({"failure_class": failure_class} if reason else {}),
                              **({"partial_receipt": partial_receipt} if partial_receipt is not None else {}))


def question_receipts(adapter, hypothesis, *, state=None) -> list[dict]:
    """Completion of explicit-input requests from one verified ledger snapshot."""
    state = adapter.ledger.read() if state is None else state
    from .requests import _alias, normalize_item
    out = []
    for raw_request in hypothesis.requested_observations:
        request = normalize_item(raw_request)
        if "input_ref" not in request:
            continue
        alias = _alias(request)
        matches = [o for o in observation_ledger.records(state).values() if alias in o["aliases"]]
        if request.get("kind") == "af2_refold":
            matches += [{"status": o["status"], "receipt": {"result_ref": o["receipt_ref"]}, "observation_id": o["obligation_id"],
                         "inline_evaluation_status": o.get("inline_evaluation_status", "complete")}
                        for o in state["obligations"].values() if o.get("source_ref") == request["input_ref"]
                        or o.get("receipt_ref") == request["input_ref"]]
        if not matches:
            continue
        complete = [m for m in matches
                    if m["status"] == "complete" and m.get("inline_evaluation_status", "complete") == "complete"]
        out.append({"request_id": request["request_id"], "status": "complete" if complete else "incomplete",
                    "protocol_id": request["protocol_id"],
                    "observation_ids": sorted(m["observation_id"] for m in matches),
                    "receipt_refs": [m["receipt"] for m in complete if m.get("receipt")]})
    return out


def operator_policy_only(record) -> bool:
    """A record only the automatic operator policy requested (never an LLM request)."""
    requests = record.get("requests") or []
    return bool(requests) and all(q.get("authority") == "operator_policy" for q in requests)


def context_entries(adapter, state, *, limit=16):
    """(snapshot entries, compact view) of advisory observations, newest first.

    Every record is a citable snapshot entry. The compact view lists the records an LLM
    requested: automatic operator-policy records are summarized in ``automatic_policy``
    and the advisory observation summary instead of crowding the LLM's own results out.
    """
    from .memory import receipt_body, snapshot_row
    rows = sorted(observation_ledger.records(state).values(), key=lambda o: (-o["queued_at"], o["observation_id"]))
    entries, view = [], []
    operator = 0
    for record in rows:
        body = receipt_body(record)
        row = snapshot_row(record, body)
        payload = row
        ref = RecordRef(adapter.origin, "receipt", "observation:" + record["observation_id"], digest(row))
        entries.append((ref, row))
        if operator_policy_only(record):
            operator += 1
            continue
        if len(view) < limit:
            item = {"detail_ref": ref.to_dict(), **{k: payload[k] for k in ("kind", "protocol_id", "molecule_key",
                                                                             "status", "barrier_contract", "failure_reason")}}
            if body:
                item["metrics"] = body.get("metrics")
                if record["kind"] == 'mouse_refold':   # names the stored RMSD by its definition
                    from .memory import mouse_rmsd_definition
                    item["rmsd_definition"] = mouse_rmsd_definition({**body, "protocol_id": record["protocol_id"]})
                if body.get('target_panel'):
                    item.update(target_panel=body['target_panel'], comparison=body['comparison'],
                                state_failures=body.get('state_failures', {}))
                if record["kind"] == "complex_prediction":
                    item["pose_support"] = body.get("pose_support")
                    # The planned models; the aggregate names the model whose samples it covers.
                    item["models"] = list((record.get("frozen_input") or {}).get("sample_models")
                                          or r_pose.DEFAULT_R_MODELS)
                    item["aggregate"] = {k: body["aggregate"].get(k) for k in ("model", "raw_label",
                                                                               "samples_consistent",
                                                                               "complete_samples", "planned_samples",
                                                                               "inconclusive_reason")}
                    # Why a published sample was invalid stays visible (not only a count).
                    if body.get("invalid_samples"):
                        item["invalid_samples"] = body["invalid_samples"][:8]
                    if body.get("support"):
                        item["support_per_model"] = {m: {k: e.get(k) for k in ("aggregate", "n_support", "n_valid",
                                                                              "n_planned")}
                                                     for m, e in body["support"]["models"].items()}
                if record["kind"] == "energy_decomposition":
                    item["decomposition"] = {k: body["decomposition"].get(k) for k in (
                        "S_self", "S_binder_neighbors", "S_target_neighbors", "selective_energy")}
            view.append(item)
    return entries, {"items": view, "shown": len(view), "total": len(rows), "operator_policy_records": operator,
                     "order": "newest_first",
                     "meaning": "Advisory observations: not strict/SU, not canonical L, experimental endpoints unmeasured. "
                                "Records only the automatic operator policy requested are not listed (see "
                                "automatic_policy and the advisory observation summary); every receipt stays citable."}
