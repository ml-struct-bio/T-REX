"""Worker adapters for advisory observations (registered explicitly by the operator).

``TREX_BACKEND_PLUGINS=trex.observations.backends:af2_observation,trex.observations.backends:esmfold2_r_observation``

Both are parent-bound diagnostic refilters in the extension contract: they never
emit canonical strict metric names and never declare panel readiness. Each
candidate carries only the controller-frozen observation payload (paths and
SHA256 of the frozen inputs); the adapter re-hashes them before building the
command, writes ``observation_launch.json`` next to the worker output, and the
parser verifies the native output against it. Authoritative verification against
the ledger record happens again at ingestion (``observations.ingest``).

``observation_af2``         unchanged canonical AF2 runner (``trex.af2_refilter_runner``),
                            seed 0, af2_refold; mouse trimer or alternate pose.
``observation_esmfold2_r``  ESMFold2 multichain sample plan (frozen seeds x frozen
                            checkpoints, full and optionally Fast) through the
                            ``trex_esmfold2_r`` method plugin and ``trex.methods.worker``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ..backend_extensions import BackendAdapter, BackendCommand
from ..methods.capability import Capability
from ..identity import digest
from ..schemas import ResultRecord

AF2_FAMILY = "observation_af2"
R_FAMILY = "observation_esmfold2_r"
LAUNCH_SCHEMA = "trex.observation-launch.v1"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


#: SHA256 of runtime files hashed in this process, keyed by their stat identity.
_RUNTIME_FILE_SHA256: dict = {}


#: Only files at least this large (model checkpoints) use the per-process stat-identity cache.
CACHED_HASH_MIN_BYTES = 64 * 1024 * 1024


def runtime_file_sha256(path) -> str:
    """SHA256 of a (possibly multi-GB) runtime file, re-read only when its stat identity changed.

    Integrity guarantee (explicit): every process hashes each file in full (streamed) the first
    time it needs it, and again whenever its resolved path, size, mtime_ns, ctime_ns, inode or
    device differs; an unchanged stat identity reuses that process's own hash. So admission
    inside the ledger lock re-hashes nothing after the snapshot view verified it (protocols.entry),
    while every controller start and every worker process still verifies the bytes. ctime cannot
    be reset by utime; only a content change that leaves every one of these fields unchanged
    would go unseen until the next process. Files below CACHED_HASH_MIN_BYTES (MSAs, configs)
    are hashed on every call: a same-size rewrite within the filesystem's timestamp
    granularity keeps the stat identity, and hashing them costs little.
    """
    from ..af2_observation import file_sha256
    file = Path(path)
    stat = file.stat()
    if stat.st_size < CACHED_HASH_MIN_BYTES:
        return file_sha256(file)
    key = (str(file.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev)
    value = _RUNTIME_FILE_SHA256.get(key)
    if value is None:
        value = _RUNTIME_FILE_SHA256[key] = file_sha256(file)
    return value


def verify_runtime_files(hashes: dict, label: str) -> None:
    """Every hash-bound runtime file must have its recorded SHA256 (see ``runtime_file_sha256``)."""
    for path, sha in hashes.items():
        if runtime_file_sha256(path) != sha:
            raise ValueError(f"{label} runtime/input changed: {path}")


def _payload(context):
    delta = context.candidate.config_delta or {}
    required = {"observation_id", "attempt", "kind", "protocol_id", "frozen"}
    if required - delta.keys():
        raise ValueError("Observation candidate lacks its frozen controller payload")
    frozen = delta["frozen"]
    for key in ("path", "reference_path"):
        if key in frozen and _sha(frozen[key]) != frozen["file_sha256" if key == "path" else "reference_sha256"]:
            raise ValueError("Frozen observation input/reference changed before dispatch")
    return delta, frozen


def _write_launch(directory: Path, value: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "observation_launch.json"
    if path.exists():
        raise ValueError("Use a fresh observation output directory")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return path


def _read_launch(directory: Path, context) -> dict:
    path = Path(directory) / "observation_launch.json"
    if not path.is_file():
        raise ValueError("observation_launch.json missing")
    value = json.loads(path.read_text())
    if value.get("schema") != LAUNCH_SCHEMA or value.get("candidate_id") != context.candidate_id:
        raise ValueError("Observation launch belongs to another candidate")
    return value


# ----------------------------------------------------------------- AF2 (mouse / alternate pose)

def _frozen_model(frozen):
    """The frozen AF2-Multimer model of an observation (a tau calibration repeat), or None (model_1)."""
    from ..af2_models import MULTIMER_MODELS
    model = frozen.get("af2_model")
    if model is not None and model not in MULTIMER_MODELS:
        raise ValueError("Invalid frozen AF2-Multimer model")
    return model


def build_af2(context) -> BackendCommand:
    from ..af2_protocol import effective_refilter_protocol, selected_observation_profile, selected_protocol
    from ..backends.af2 import prepare_af2_refilter_launch
    from ..campaign.runtime.paths import RuntimePaths
    delta, frozen = _payload(context)
    if selected_observation_profile() != frozen["axes_profile"] or selected_protocol() != "af2_refold":
        raise ValueError("AF2 observation needs the campaign canonical observation environment (af2_refold)")
    paths = RuntimePaths.from_environment(default_repo_root=REPOSITORY_ROOT)
    output = Path(context.output_root) / "observation"
    # Tau calibration repeats carry a frozen advisory evaluator seed; all other
    # advisory observations use the canonical seed 0.
    seed = frozen.get("evaluator_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Invalid frozen advisory evaluator seed")
    # A tau calibration repeat under the drawing rule runs the model of the member's canonical L.
    model = _frozen_model(frozen)
    af2_delta = {**({} if seed == 0 else {"advisory_evaluator_seed": seed}),
                 **({"model_names": model} if model is not None else {})}
    launch = prepare_af2_refilter_launch(
        output_dir=output, parent_pdb=Path(frozen["path"]), target_chain=",".join(frozen["target_chains"]),
        binder_chain=frozen["binder_chain"], gpu_id=context.gpu_id, python=paths.complexa_python,
        community_root=paths.community_models_root, af2_data_dir=paths.af2_data_dir, trex_repo_root=paths.repo_root,
        candidate_id=context.candidate.candidate_id, campaign_seed=context.campaign_seed,
        config_delta=af2_delta,
        metric_reference_pdb=Path(frozen["reference_path"]))
    if "--seed" not in launch.argv or launch.argv[launch.argv.index("--seed") + 1] != str(seed):
        raise ValueError("Advisory AF2 observation must use its frozen evaluator seed")
    _write_launch(output, {"schema": LAUNCH_SCHEMA, "family": AF2_FAMILY, "candidate_id": context.candidate.candidate_id,
                           "observation_id": delta["observation_id"], "attempt": delta["attempt"], "kind": delta["kind"],
                           "protocol_id": delta["protocol_id"], "input_sha256": frozen["file_sha256"],
                           "reference_sha256": frozen["reference_sha256"], "axes_profile": frozen["axes_profile"],
                           "evaluator_seed": seed,
                           "expected_protocol": effective_refilter_protocol("af2_refold", af2_delta),
                           "parent_pdb_sha256": _sha(context.parent_pdb) if context.parent_pdb else None})
    return BackendCommand(argv=launch.argv, output_dir=launch.output_dir, env=launch.environment)


def parse_af2(directory, context) -> list[ResultRecord]:
    from ..af2_observation import verify_observation
    directory = Path(directory)
    launch = _read_launch(directory, context)
    report_path = directory / "af2_refilter_result.json"
    if not report_path.is_file():
        failure = directory / "worker.log"
        raise ValueError("AF2 observation produced no receipt" + (f" (log {failure})" if failure.exists() else ""))
    report = json.loads(report_path.read_text())
    axes = verify_observation(report, directory)
    execution = report.get("execution_input") or {}
    if (report.get("observation_profile") != launch["axes_profile"]
            or execution.get("seed") != launch.get("evaluator_seed", 0)
            or execution.get("input_sha256") != launch["input_sha256"]
            or report["metric_audit"]["metric_reference_sha256"] != launch["reference_sha256"]
            or report.get("scoring_protocol") != launch["expected_protocol"]):
        raise ValueError("AF2 observation receipt differs from its frozen launch")
    native = (report.get("native_metrics") or {}).get("binder_scrmsd_ca")
    metrics = {f"{AF2_FAMILY}_pLDDT": axes["plddt"] * 100.0, f"{AF2_FAMILY}_iPAE": axes["i_pae"],
               f"{AF2_FAMILY}_RMSD_A": axes["binder_scrmsd_ca"]}
    if native is not None:
        metrics[f"{AF2_FAMILY}_target_frame_RMSD_A"] = float(native)
    if report["metrics"].get("iptm") is not None:
        metrics[f"{AF2_FAMILY}_ipTM"] = float(report["metrics"]["iptm"])
    rid = f"{AF2_FAMILY}_" + digest({"candidate": context.candidate_id, "observation": launch["observation_id"]})[:24]
    return [ResultRecord(
        result_id=rid, parent_ids=list(context.parent_ids), target_id=context.target_id, method_family=AF2_FAMILY,
        metrics=metrics,
        gpu_h=0.0, exit_status="ok",
        bins={"evaluation_status": "native_complete", "observation_id": launch["observation_id"],
              "observation_kind": launch["kind"], "protocol_id": launch["protocol_id"],
              "role": "advisory_observation", "canonical_primary": "false",
              "evaluator_seed": str(launch.get("evaluator_seed", 0))},
        artifacts={"af2_report_path": str(report_path.resolve()), "af2_report_sha256": _sha(report_path),
                   "observation_launch": str((directory / "observation_launch.json").resolve())},
        tick_id=context.tick_id)]


def af2_observation() -> BackendAdapter:
    return BackendAdapter(
        capability=Capability(family=AF2_FAMILY, default_operator_id=AF2_FAMILY, default_lane_id="advisory_observation",
            default_cost_class="diagnostic", runtime_bucket_id="rb_observation_af2_v1", availability="available",
            allowed_params={"num_evaluations": (1, 1)}, integer_params=frozenset({"num_evaluations"}),
            role="refilter", requires_parent_pdb=True, outputs_diagnostic_only=True,
            notes="Advisory AF2 observation (mouse trimer or alternate pose) dispatched only from a ledger "
                  "observation record; never a Planner method, never strict/SU."),
        build_command=build_af2, parse_output=parse_af2, budget_parameters=("num_evaluations",),
        budget_defaults={"num_evaluations": 1}, eval_budget_cap=1, hard_ceiling_seconds=7200,
        evidence_kind="independent_evaluation")


# ----------------------------------------------------------------- ESMFold2 multichain R

def build_r(context) -> BackendCommand:
    from ..methods.adapters import build_launch
    from ..methods.catalog import load_definition
    from ..methods.contracts import digest as method_digest, write_json
    delta, frozen = _payload(context)
    definition = load_definition("trex_esmfold2_r.adapter:definition", "esmfold2_r_multichain")
    candidate = replace(context.candidate, config_delta={}, method_family="esmfold2_r_multichain")
    command = build_launch(replace(context, candidate=candidate, parent_pdb=Path(frozen["path"])), definition=definition)
    path = command.output_dir / "launch.json"
    launch = json.loads(path.read_text())
    runtime = {"asset_digest": launch["protocol"]["asset_digest"],
               "environment_sha256": launch["protocol"]["environment_sha256"],
               "plugin_source_sha256": launch["protocol"]["plugin_source_sha256"],
               "integration_sha256": launch["protocol"]["integration_sha256"],
               "worker_sha256": launch["protocol"]["worker_sha256"]}
    expected = frozen["r_evaluator"]
    from .requests import r_evaluator
    if r_evaluator({"runtime_identity": runtime}, delta["protocol_spec_sha256"]) != expected:
        raise ValueError("ESMFold2 runtime differs from the qualified R evaluator identity")
    seeds = list(frozen["sample_seeds"])
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("R sample seeds must be one contiguous frozen range")
    target_chains = [entry["chain"] for entry in launch["target"].get("chains", [launch["target"]])]
    # The launch names campaign chains; the frozen input labels them by position (chain_labels).
    campaign = (frozen.get("chain_labels") or {}).get("campaign_target_chains", frozen["target_chains"])
    if target_chains != list(campaign):
        raise ValueError("R target chains differ from the frozen observation")
    from .r_pose import DEFAULT_R_MODELS, R_MODELS
    models = list(frozen.get("sample_models") or DEFAULT_R_MODELS)
    if not models or len(set(models)) != len(models) or any(m not in R_MODELS for m in models):
        raise ValueError("R sample models must be distinct frozen ESMFold2 checkpoints")
    launch["seed"] = seeds[0]
    launch["protocol"]["observation"] = {"observation_id": delta["observation_id"], "protocol_id": delta["protocol_id"],
                                         "protocol_spec_sha256": delta["protocol_spec_sha256"], "sample_seeds": seeds,
                                         "sample_models": models, "sequence_input": frozen["sequence_input"]}
    launch["protocol_sha256"] = method_digest(launch["protocol"])
    write_json(path, launch)
    _write_launch(command.output_dir, {"schema": LAUNCH_SCHEMA, "family": R_FAMILY,
                                       "candidate_id": context.candidate.candidate_id,
                                       "observation_id": delta["observation_id"], "attempt": delta["attempt"],
                                       "kind": delta["kind"], "protocol_id": delta["protocol_id"],
                                       "method_launch_sha256": _sha(path), "sample_seeds": seeds,
                                       "sample_models": models, "reference_sha256": frozen["reference_sha256"]})
    return command


def parse_r(directory, context) -> list[ResultRecord]:
    from ..methods.contracts import complex_identity, inside, sha256
    from ..methods.output_contract import validate_completion, validate_launch
    directory = Path(directory)
    observation = _read_launch(directory, context)
    launch_path = directory / "launch.json"
    if _sha(launch_path) != observation["method_launch_sha256"]:
        raise ValueError("Method launch changed after dispatch")
    launch = json.loads(launch_path.read_text())
    validate_launch(directory, launch, context, refilter=True)
    samples = []
    for path in sorted(directory.glob("completed_*.json")):
        row = json.loads(path.read_text())
        if row.get("status") != "completed" or row.get("launch_sha256") != sha256(launch_path):
            raise ValueError(f"Invalid completion marker: {path.name}")
        for name, expected in row["files"].items():
            if sha256(inside(directory, name)) != expected:
                raise ValueError(f"Changed completed artifact: {name}")
        report = json.loads(inside(directory, row["assessment"]).read_text())
        validate_completion(launch, row, report, refilter=True)
        complex_identity(inside(directory, row["pdb"]), launch["target"]["sequence"], row["binder_sequence"])
        samples.append({"completion": path.name, "pdb": row["pdb"], "assessment": row["assessment"],
                        "confidence": report.get("confidence_file"), "seed": report.get("sample_seed"),
                        "model": report.get("esmfold2_checkpoint", "esmfold2_full"), "files": row["files"]})
    failure = directory / "failure.json"
    if not samples and failure.is_file():
        detail = json.loads(failure.read_text())
        raise ValueError(f"esmfold2_r_multichain {detail.get('stage')}: {detail.get('exception')}: {detail.get('message')}")
    planned = len(observation["sample_seeds"]) * len(observation.get("sample_models") or ["esmfold2_full"])
    rid = f"{R_FAMILY}_" + digest({"candidate": context.candidate_id, "observation": observation["observation_id"]})[:24]
    return [ResultRecord(
        result_id=rid, parent_ids=list(context.parent_ids), target_id=context.target_id, method_family=R_FAMILY,
        metrics={f"{R_FAMILY}_completed_samples": float(len(samples)), f"{R_FAMILY}_planned_samples": float(planned)},
        gpu_h=0.0, exit_status="ok",
        bins={"evaluation_status": "native_complete" if len(samples) == planned else "native_partial",
              "observation_id": observation["observation_id"], "observation_kind": observation["kind"],
              "protocol_id": observation["protocol_id"], "role": "advisory_observation", "canonical_primary": "false"},
        artifacts={"method_launch": str(launch_path.resolve()), "observation_launch": str((directory / "observation_launch.json").resolve()),
                   "samples": json.dumps(samples, sort_keys=True), "output_dir": str(directory.resolve())},
        tick_id=context.tick_id)]


def esmfold2_r_observation() -> BackendAdapter:
    return BackendAdapter(
        capability=Capability(family=R_FAMILY, default_operator_id=R_FAMILY, default_lane_id="advisory_observation",
            default_cost_class="diagnostic", runtime_bucket_id="rb_observation_esmfold2_r_v1", availability="available",
            allowed_params={"num_evaluations": (1, 1)}, integer_params=frozenset({"num_evaluations"}),
            role="refilter", requires_parent_pdb=True, outputs_diagnostic_only=True,
            notes="Advisory ESMFold2 full multichain R observation (esmfold2_complex_prediction) dispatched only from a "
                  "ledger observation record; raw pose diagnostics, never strict/SU or binding."),
        build_command=build_r, parse_output=parse_r, budget_parameters=("num_evaluations",),
        budget_defaults={"num_evaluations": 1}, eval_budget_cap=1, hard_ceiling_seconds=7 * 24 * 3600,
        evidence_kind="independent_evaluation")
