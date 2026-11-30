"""Explicitly loaded Proton custom seq_redesign extension, native scores only."""
from __future__ import annotations

import json
from pathlib import Path

from ..af2_observation import file_sha256
from ..backend_extensions import BackendAdapter, BackendCommand
from ..backends.process_management import isolated_subprocess_environment
from ..methods.capability import Capability
from ..identity import atomic_json, digest
from ..schemas import ResultRecord
from .outputs import read_outputs
from .contracts import MAX_INDEPENDENT_OUTPUTS, MAX_SOLVER_SEED

FAMILY = "proton_pottsmpnn_redesign"


def build_command(ctx):
    authority = ctx.candidate.intent_contract.get("proton_execution")
    if not authority or authority["parent_ref"]["local_id"] != ctx.candidate.parent_result_id:
        raise ValueError("Proton requires registered parent/center authority")
    request = authority["request"]
    if ctx.parent_pdb is None or file_sha256(ctx.parent_pdb) != request["parent_sha256"]:
        raise ValueError("Dispatch substituted Proton parent pose")
    root = ctx.output_root / ctx.candidate.candidate_id
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'native').exists():
        raise ValueError('Proton requires a fresh native attempt directory')
    request_path = root / "proton_request.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Proton request path reused with different work")
    atomic_json(request_path, request)
    python = Path(authority["python"])
    source = Path(__file__).resolve().parents[2]
    env = isolated_subprocess_environment(python.parent.parent)
    env.update(PYTHONPATH=str(source), OMP_NUM_THREADS=str(request["cpu_threads"]), CUDA_VISIBLE_DEVICES="")
    return BackendCommand(argv=(str(python), "-m", "trex.proton.runner", "--request", str(request_path),
                                "--output", str(root / "native")), output_dir=root, cwd=source, env=env)


def parse_output(output_dir, ctx):
    # Controller owns worker state in the wrapper; native owns its fresh child.
    # A directory without proton_request.json is read as a direct native output directory.
    output_dir = Path(output_dir)
    if (output_dir / 'proton_request.json').is_file():
        output_dir = output_dir / 'native'
    try:
        data = read_outputs(output_dir)
        request = json.loads((output_dir / "request.json").read_text())
    except OSError as exc:
        raise ValueError(f'Incomplete Proton native output: {exc}') from exc
    if request["mode"] not in {"paired_qualification", "campaign_design"}:
        raise ValueError("Standalone control smoke cannot enter campaign archive")
    registration_path = Path(request["parent_registration"])
    if file_sha256(registration_path) != request["parent_registration_sha256"]:
        raise ValueError("Paired parent registration changed")
    registration = json.loads(registration_path.read_text())
    if registration["admission"]["status"] != "admissible":
        raise ValueError("Unadmitted parent")
    expected_parent = registration["frozen_parent"]["sha256"]
    if not ctx.parent_pdb_path or file_sha256(Path(ctx.parent_pdb_path)) != expected_parent:
        raise ValueError("Parser parent/reference mismatch")
    records = []
    for endpoint in data["endpoints"]:
        r = endpoint["receipt"]
        diagnostic_bins, diagnostic_artifacts = (independent_diagnostics(r)
            if request["mode"] == "campaign_design" else ({}, {}))
        rid = digest([ctx.candidate_id, r["design_key"]])
        records.append(ResultRecord(result_id=rid, parent_ids=list(ctx.parent_ids), method_family=FAMILY,
            target_id=ctx.target_id,
            metrics=archive_metrics(r), 
            gpu_h=0., exit_status="ok",  tick_id=ctx.tick_id or None,
            bins={"needs_canonical_score_conversion": "1", "native_stage": "terminal_solver_endpoint",
                  "final_emission_ordinal": str(r["final_emission_ordinal"]), "binder_sequence": r["canonical_sequence"],
                  "proton_design_key": r["design_key"], "comparison_group_id": r["comparison_group_id"],
                  "proton_lambda": str(r["lambda"]), "proton_solver_seed": str(r["solver_seed"]),
                  "proton_arm_status": "complete",
                  "origin_parent_key": registration["origin_parent_key"],
                  "root_ref": json.dumps(registration["root_ref"], sort_keys=True),
                  "experimental_pH_selectivity": "unmeasured", "cost_basis": "worker_receipt_only",
                  **diagnostic_bins},
            artifacts={"pdb_path": endpoint["pdb_path"],
                       "metric_reference_pdb": endpoint["metric_reference_pdb"],
                       "proton_receipt": endpoint["receipt_path"], "proton_receipt_sha256": endpoint["receipt_sha256"],
                       "parent_registration": str(registration_path),
                       "parent_registration_sha256": request["parent_registration_sha256"],
                       **diagnostic_artifacts}))
    for endpoint in data.get("inadmissible_endpoints", []):
        # The over-cap terminal output keeps its canonical sequence
        # and edits. No structure path: it can never be offered to L or SU.
        r = endpoint["receipt"]
        diagnostic_bins, diagnostic_artifacts = (independent_diagnostics(r)
            if request["mode"] == "campaign_design" else ({}, {}))
        rid = digest([ctx.candidate_id, r["design_key"]])
        records.append(ResultRecord(result_id=rid, parent_ids=list(ctx.parent_ids), method_family=FAMILY,
            target_id=ctx.target_id,
            metrics=archive_metrics(r), 
            gpu_h=0., exit_status="ok",  tick_id=ctx.tick_id or None,
            bins={"native_stage": "terminal_solver_endpoint_inadmissible",
                  "final_emission_ordinal": str(r["final_emission_ordinal"]), "binder_sequence": r["canonical_sequence"],
                  "proton_design_key": r["design_key"], "comparison_group_id": r["comparison_group_id"],
                  "proton_lambda": str(r["lambda"]), "proton_solver_seed": str(r["solver_seed"]),
                  "proton_arm_status": "inadmissible", "inadmissible_reason": r["inadmissible_reason"],
                  "canonical_edit_count": str(r["canonical_edit_count"]),
                  "canonical_edit_cap": str(r["canonical_edit_cap"]),
                  "evaluation_status": "not_admitted_inadmissible",
                  "origin_parent_key": registration["origin_parent_key"],
                  "root_ref": json.dumps(registration["root_ref"], sort_keys=True),
                  "experimental_pH_selectivity": "unmeasured", "cost_basis": "worker_receipt_only",
                  **diagnostic_bins},
            artifacts={"canonical_edits": json.dumps(r["canonical_edits"], sort_keys=True),
                       "proton_receipt": endpoint["receipt_path"], "proton_receipt_sha256": endpoint["receipt_sha256"],
                       "parent_registration": str(registration_path),
                       "parent_registration_sha256": request["parent_registration_sha256"],
                       **diagnostic_artifacts}))
    return records


ARCHIVE_SCORE_FIELDS = ("H_stab", "final_potts_energy", "selective_energy", "S_self", "S_binder_neighbors",
                        "S_target_neighbors", "standardized_delta_H_stab", "standardized_delta_selective")


def independent_diagnostics(receipt: dict) -> tuple[dict, dict]:
    """Keep verified native diagnostics reachable through the existing result lookup.

    Independent runs have no paired-group projection. Store the
    structured native detail as JSON in the string-valued artifact map; the
    immutable result row binds it together with the native receipt SHA256.
    Compact rows keep small diagnostic summaries and the exact result ref.
    """
    keys = ("design_key", "comparison_group_id", "lambda", "solver_seed", "status",
            "token_sequence", "noncenter_acid_state_tokens", "canonical_edits",
            "canonical_edit_count", "canonical_edit_cap", "center_introduction_edits",
            "native_max_mutations", "native_mutation_cap_semantics", "noncenter_canonical_edit_count",
            "normalization", "normalization_spread", "interface_linkage_diagnostic",
            "per_center", "objective_delta", "standardized_stability_selectivity_delta", "objective_components_note",
            "output_seed_semantics", "final_sequence_binder_protonation_dH",
            "titratable_positions", "convention", "interpretation", "phenotype",
            *ARCHIVE_SCORE_FIELDS)
    detail = {key: receipt[key] for key in keys if key in receipt}
    detail["meaning"] = ("Native model diagnostics, not measured pH selectivity or binding energy. "
        "Standardized deltas on uninformative normalization axes are unit artefacts, not effects.")
    bins = {}
    if "canonical_edit_count" in receipt:
        bins["proton_canonical_edit_count"] = str(receipt["canonical_edit_count"])
    acid = receipt.get("noncenter_acid_state_tokens") or {}
    if "count" in acid:
        bins["proton_noncenter_acid_state_count"] = str(acid["count"])
    for axis, status in (receipt.get("normalization_spread") or {}).items():
        if axis in {"stability_axis", "selective_axis"}:
            bins["proton_normalization_" + axis] = str(status)
    return bins, {"proton_native_diagnostics_json": json.dumps(detail, sort_keys=True, allow_nan=False)}


def archive_metrics(receipt: dict) -> dict:
    """Flat archive columns; a receipt without ``final_potts_energy`` supplies ``whole_system_H``."""
    values = dict(receipt)
    if "final_potts_energy" not in values and "whole_system_H" in values:
        values["final_potts_energy"] = values["whole_system_H"]  # read-side alias for receipts with whole_system_H only
    parts = values.get("interface_linkage_diagnostic") or {}
    for column, part in (("S_self", "self"), ("S_binder_neighbors", "binder_neighbors"),
                         ("S_target_neighbors", "target_neighbors")):
        if column not in values and part in parts:
            values[column] = parts[part]
    return {"proton_" + k: float(values[k]) for k in ARCHIVE_SCORE_FIELDS if values.get(k) is not None}


def backend():
    # Explicit TREX_BACKEND_PLUGINS=trex.proton.adapter:backend opts in. The
    # controller binds exact native inputs; certification is optional.
    return BackendAdapter(capability=Capability(family=FAMILY, default_operator_id="proton_independent_v1",
        default_lane_id="campaign", default_cost_class="diagnostic", runtime_bucket_id="proton_v6_cpu_v1",
        availability="available", allowed_params={"max_outputs": (1, MAX_INDEPENDENT_OUTPUTS), 'combined_lambda':(0.,1.),
            'solver_seed':(0,MAX_SOLVER_SEED)}, integer_params=frozenset({"max_outputs",'solver_seed'}),
        role="seq_redesign", requires_parent_pdb=True, outputs_diagnostic_only=True),
        build_command=build_command, parse_output=parse_output, budget_parameters=("max_outputs",),
        # Work-unit defaults contain counts only. Lambda and seed defaults are
        # resolved by contracts.execution_arms, not multiplied into the budget.
        budget_defaults={"max_outputs": 1},
        # Use the supported supervision ceiling; campaign lease/deadline limits work.
        eval_budget_cap=MAX_INDEPENDENT_OUTPUTS, hard_ceiling_seconds=7 * 24 * 3600)
