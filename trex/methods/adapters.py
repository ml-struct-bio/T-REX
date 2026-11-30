"""Explicit optional adapters. No dependency import or GPU work at registration."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import partial
from pathlib import Path

from ..backend_extensions import BackendAdapter, BackendCommand
from ..backend_contracts import check_target_support
from ..backend_manifest import load_manifest
from .catalog import NativeMethod, definition_for, load_definition
from .output_contract import validate_launch, validate_completion
from .critic import critic_policy
from .capability import Capability, normalize_category
from ..output_identity import annotate_output_identity
from ..schemas import ResultRecord
from .contracts import (
    complex_identity, digest, finite_metrics, inside,
    environment_hash, integration_hash, resource_environment, runtime_config, sha256, target_identity, translate_hotspots, verify_assets, write_json,
    verified_asset_identities,
)


def check_runtime(family, *, require_qualification=None, definition=None):
    if require_qualification is None:
        from ..qualification.policy import required
        require_qualification = required()
    definition = definition or definition_for(family)
    runtime = runtime_config(family, definition=definition)
    resource_environment(runtime, family, definition=definition)
    asset_digest = verify_assets(runtime, family, definition=definition)
    definition.validate_dependencies(runtime, require_qualification)
    if require_qualification:
        path = runtime.get("gpu_qualification")
        if not path:
            raise ValueError(f"{family}: end-to-end GPU qualification is pending")
        qualification = json.loads(Path(path).read_text())
        if (qualification.get("status") != "passed"
                or qualification.get("family") != family
                or qualification.get("integration_sha256") != integration_hash()
                or qualification.get("environment_sha256") != environment_hash(runtime)
                or qualification.get("asset_digest") != asset_digest
                or qualification.get("adapter_sha256") != sha256(__file__)
                or qualification.get("worker_sha256") != sha256(Path(__file__).with_name("worker.py"))
                or qualification.get("plugin_source_sha256") != definition.source_hash()):
            raise ValueError(f"{family}: GPU qualification does not match this runtime")
    return runtime, asset_digest


def preflight(family, *, definition=None):
    try:
        check_runtime(family, definition=definition)
        from ..qualification.policy import required
        return True, ("Pinned source, checkpoint hashes and GPU qualification verified" if required()
                      else "Pinned source and checkpoint hashes verified; certification not requested")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def build_launch(context, *, qualification_smoke=False, definition=None):
    """Smoke preparation is operator-only; never an LLM-controllable setting."""
    family = context.candidate.method_family
    definition = definition or definition_for(family)
    spec = definition.spec
    if definition.family != family:
        raise ValueError("Method definition differs from candidate")
    refilter = definition.refilter
    check_target_support(context, spec["target_support"])
    runtime, asset_digest = check_runtime(family, require_qualification=False if qualification_smoke else None, definition=definition)
    # Identities of the assets just verified; the worker compares them instead of re-reading.
    asset_identity = verified_asset_identities(runtime)
    if context.target.forbidden_surfaces:
        raise ValueError("Forbidden-surface conditioning is not implemented by this adapter")
    target = target_identity(context.target_pdb, context.target.chain_ids)
    mapped_hotspots = translate_hotspots(context.target.hotspots, target)
    options = dict(context.candidate.config_delta)
    allowed = set(spec["parameters"])
    if options.keys() - allowed:
        raise ValueError("Unreviewed method setting")
    # The launch is also callable directly by operator qualification. Check enum
    # choices here rather than relying only on the Planner's registry validator.
    extra_parameters = {}
    for name in allowed - set(spec["work_budget"]["parameters"]):
        parameter_spec = spec["parameters"][name]
        value = options.get(name, parameter_spec["default"])
        try:
            extra_parameters[name] = normalize_category(value, parameter_spec["values"])
        except ValueError:
            raise ValueError(f"Unreviewed method setting: {name}={value!r}") from None
    parameter = spec["work_budget"]["parameters"][0]
    count = options.get(parameter, spec["parameters"][parameter]["default"])
    limits = spec["parameters"][parameter]
    if isinstance(count, bool) or not isinstance(count, int) or not limits["min"] <= count <= limits["max"]:
        raise ValueError(f"Job count must be an integer in [{limits['min']},{limits['max']}]")
    if count > spec["work_budget"]["cap"]:
        raise ValueError("Job count exceeds method work budget cap")
    if refilter and count != 1:
        raise ValueError("Refilter protocol evaluates one explicitly selected parent")
    lower, upper = context.length_range
    if (type(lower) is not int or type(upper) is not int
            or not (spec["length_range"][0] <= lower <= upper <= spec["length_range"][1])):
        raise ValueError(f"Binder length range must be integer bounds within {spec['length_range']}")
    if type(context.campaign_seed) is not int:
        raise ValueError("Campaign seed must be an integer")
    out = context.output_root.resolve() / "results"
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh output directory; automatic resume is disabled")
    out.mkdir(parents=True, exist_ok=True)
    target_file = out / ("target" + context.target_pdb.suffix)
    target_file.write_bytes(context.target_pdb.read_bytes())
    target["file"] = target_file.name
    parent = None
    if refilter:
        if context.parent_pdb is None or not context.parent_result_id:
            raise ValueError("Independent refilter requires a concrete parent complex")
        identity = complex_identity(context.parent_pdb, target["sequence"])
        path = out / ("parent" + context.parent_pdb.suffix)
        path.write_bytes(context.parent_pdb.read_bytes())
        parent = {**identity, "file": path.name, "sha256": sha256(path),
                  "result_id": context.parent_result_id}
    seed_material = context.candidate.candidate_id
    if context.campaign_seed:
        seed_material = f"{context.campaign_seed}:{context.target.target_id}:{family}:{seed_material}"
    seed = int(hashlib.sha256(seed_material.encode()).hexdigest()[:8], 16) % (2**31)
    resources = resource_environment(runtime, family, definition=definition)
    scientific = {"resource_environment": resources, "family": family, "upstream_revision": runtime["revision"],
                  "asset_digest": asset_digest, "integration_sha256": integration_hash(),
                  "environment_sha256": environment_hash(runtime), **definition.protocol(runtime),
                  "plugin_source_sha256": definition.source_hash(),
                  "worker_sha256": sha256(Path(__file__).with_name("worker.py"))}
    if extra_parameters:
        scientific["search_parameters"] = extra_parameters
    manifest = {"schema": "trex.method-launch.v1", "family": family,
                "method_provider": definition.provider, "method_definition": spec,
                "candidate_id": context.candidate.candidate_id,
                "target_id": context.target.target_id, "target": target, "parent": parent,
                "runtime": runtime, "seed": seed, "campaign_seed": context.campaign_seed, "count": count,
                "length_range": [lower, upper], "hotspots_author": context.target.hotspots,
                "hotspots_sequence": mapped_hotspots, "protocol": scientific,
                "protocol_sha256": digest(scientific), "qualification_smoke": qualification_smoke,
                "asset_identity": asset_identity}
    if extra_parameters:
        manifest["search_parameters"] = extra_parameters
    prepared = definition.prepare(out, manifest)
    if prepared:
        manifest["input_files"] = prepared
    path = out / "launch.json"
    write_json(path, manifest)
    repo_root = Path(__file__).resolve().parents[2]
    env = {"PYTHONPATH": os.pathsep.join((str(repo_root), str(definition.source_root), runtime["repo"])),
           "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env.update(resources)
    env.update(definition.launch_environment(out, runtime))
    return BackendCommand(
        argv=(runtime["python"], "-m", "trex.methods.worker", str(path)),
        output_dir=out, cwd=Path(runtime["repo"]), env=env)


def _parse_output(directory, context):
    directory = Path(directory)
    launch_path = directory / "launch.json"
    if not launch_path.is_file():
        return []
    launch = json.loads(launch_path.read_text())
    family = launch["family"]
    if (family != context.method_family or launch["candidate_id"] != context.candidate_id
            or launch["target_id"] != context.target_id):
        raise ValueError("Launch/parser provenance differs")
    if sha256(inside(directory, launch["target"]["file"])) != launch["target"]["sha256"]:
        raise ValueError("Target changed since launch")
    failure = directory / "failure.json"
    if not any(directory.glob("completed_*.json")) and failure.is_file():
        detail = json.loads(failure.read_text())
        raise ValueError(f'{family} {detail.get("stage")}: {detail.get("exception")}: {detail.get("message")}')
    definition = (load_definition(launch["method_provider"], family)
                  if "method_provider" in launch else definition_for(family))
    if "plugin_source_sha256" in launch.get("protocol", {}) and definition.source_hash() != launch["protocol"]["plugin_source_sha256"]:
        raise ValueError("Plugin changed since launch")
    validate_launch(directory, launch, context, refilter=definition.refilter)
    definition.collect(directory, launch)
    records = []
    for path in sorted(directory.glob("completed_*.json")):
        row = json.loads(path.read_text())
        if row.get("status") != "completed" or row.get("launch_sha256") != sha256(launch_path):
            raise ValueError(f"Invalid completion marker: {path.name}")
        for name, expected in row["files"].items():
            if sha256(inside(directory, name)) != expected:
                raise ValueError(f"Changed completed artifact: {name}")
        pdb = inside(directory, row["pdb"])
        complex_identity(pdb, launch["target"]["sequence"], row["binder_sequence"])
        metrics = finite_metrics(row["metrics"])
        if any(not k.startswith(family + "_") for k in metrics):
            raise ValueError("Native metrics must have a family-specific namespace")
        sidecar = inside(directory, row["assessment"])
        report = json.loads(sidecar.read_text())
        validate_completion(launch, row, report, refilter=definition.refilter)
        result_id = digest({"candidate": context.candidate_id, "output": path.name})[:24]
        bins = {"evaluation_status": "completed", "scoring_protocol_status": "verified",
                "scoring_protocol_sha256": launch["protocol_sha256"],
                "target_sequence_sha256": hashlib.sha256(launch["target"]["sequence"].encode()).hexdigest(),
                "binder_sequence": row["binder_sequence"]}
        policy = critic_policy(launch)
        if policy is not None:
            if report.get("critic_policy") != policy:
                raise ValueError("Assessment critic policy differs from launch")
            bins.update(critic_usage=policy["usage"], critic_scope=policy["scope"],
                        held_out_evaluation="false", differentiated_through="false")
        if not definition.refilter:
            bins["generation_launch_id"] = context.candidate_id
        record = ResultRecord(
            result_id=f"{family}_{result_id}", parent_ids=list(context.parent_ids),
            target_id=context.target_id, method_family=family,
            metrics=metrics, gpu_h=0.0,
            exit_status="ok", bins=bins,
            artifacts={"pdb_path": str(pdb), "assessment_json": str(sidecar),
                       "method_launch": str(launch_path)},
            tick_id=context.tick_id,
        )
        records.append(annotate_output_identity(
            record, target_pdb=inside(directory, launch["target"]["file"]),
            target_chains=launch["target"]["chain"].split(",")))
    failure = directory / "failure.json"
    if not records and failure.is_file():
        detail = json.loads(failure.read_text())
        raise ValueError(f'{family} {detail.get("stage")}: {detail.get("exception")}: {detail.get("message")}')
    return records


def create_adapter(method):
    definition = definition_for(method) if isinstance(method, str) else method
    if not isinstance(definition, NativeMethod):
        raise TypeError("A NativeMethod definition is required")
    data, ranges, defaults, integers = load_manifest(definition.manifest)
    family = definition.family
    return BackendAdapter(
        capability=Capability(
            family=family, default_operator_id=family, default_lane_id=family,
            default_cost_class=data.get("cost_class"),
            runtime_bucket_id=data["runtime_bucket_id"], availability="available",
            preflight=partial(preflight, family, definition=definition), allowed_params=ranges,
            integer_params=frozenset(integers),
            role=data["role"], requires_parent_pdb=data["role"] != "generator",
            outputs_diagnostic_only=True,
            notes=data["notes"] + " Registration is not GPU qualification. Hash/pin and end-to-end preflight must pass. Native metrics do not measure affinity, pH selectivity or cross-reactivity."),
        build_command=partial(build_launch, definition=definition), parse_output=parse_output,
        exact_binder_length_range=tuple(data["length_range"]) if data.get("requires_exact_binder_length") else None,
        budget_parameters=tuple(data["work_budget"]["parameters"]),
        budget_defaults={k: defaults[k] for k in data["work_budget"]["parameters"]},
        eval_budget_cap=data["work_budget"]["cap"],
        hard_ceiling_seconds=data["execution"]["hard_ceiling_seconds"],
        incremental_parse_interval_seconds=data["execution"].get("incremental_parse_interval_seconds"),
        advisory_score_prefix=family + "_",
        advisory_score_directions=data.get("advisory_scores", {}),
        target_support=data["target_support"], evidence_kind=data["evidence_kind"],
        native_definition=definition,
        prepare_qualification=partial(build_launch, definition=definition, qualification_smoke=True),
    )


def esmfold2_full(): return create_adapter("esmfold2_full")
def esmfold2_fast(): return create_adapter("esmfold2_fast")
def esmfold2_design(): return create_adapter("esmfold2_design")
def guideflip(): return create_adapter("guideflip")
def protenix_v2(): return create_adapter("protenix_v2")

def parse_output(directory, context):
    try:
        return _parse_output(directory, context)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed method output ({type(exc).__name__}): {exc}") from exc
