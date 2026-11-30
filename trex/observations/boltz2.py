"""Official Boltz-2 CLI adapter; scoped advisory observations, never canonical SU."""
import csv
import json
from pathlib import Path

from ..backend_extensions import BackendAdapter, BackendCommand
from ..methods.capability import Capability
from ..identity import digest
from ..schemas import ResultRecord
from .backends import _payload, _write_launch, _read_launch, _sha, verify_runtime_files, LAUNCH_SCHEMA

FAMILY = "observation_boltz2"


def validate_runtime(runtime, sequence_spec):
    if not isinstance(runtime, dict):
        raise ValueError("Boltz-2 needs a qualified predictor_runtime")
    required = {"python", "cache", "checkpoint", "target_msa", "target_msa_sha256", "files"}
    if required - runtime.keys():
        raise ValueError("Incomplete Boltz-2 runtime/MSA binding")
    if not Path(runtime["python"]).is_file() or not Path(runtime["cache"]).is_dir():
        raise ValueError("Boltz-2 runtime paths unavailable")
    hashes = runtime["files"]
    if not isinstance(hashes, dict) or runtime["checkpoint"] not in hashes or runtime["target_msa"] not in hashes:
        raise ValueError("Checkpoint and target MSA must be hash-bound")
    # Hashed once per stat identity and process, not at every admission in the ledger lock.
    verify_runtime_files(hashes, "Boltz-2")
    if hashes[runtime["target_msa"]] != runtime["target_msa_sha256"]:
        raise ValueError("Target MSA hash mismatch")
    with Path(runtime["target_msa"]).open() as handle:
        rows = csv.DictReader(handle)
        first = next(rows, None)
    if not first or set(first) != {"sequence", "key"}:
        raise ValueError("Boltz-2 target MSA needs official multichain sequence,key CSV")
    targets = [seq for _, seq in sequence_spec["chains"][:-1]]
    query = ''.join(c for c in first['sequence'] if not c.islower() and c not in '-.')
    if not targets or any(seq != query for seq in targets):
        raise ValueError("Frozen MSA query must match every target chain (this protocol is homomeric)")
    return runtime


def build(context):
    delta, frozen = _payload(context)
    runtime = validate_runtime(frozen.get("predictor_runtime"), frozen["sequence_input"])
    if frozen.get("sample_models") != ["boltz2"]:
        raise ValueError("Boltz-2 launch cannot substitute another checkpoint")
    output = Path(context.output_root) / "observation"
    launch = {"schema": LAUNCH_SCHEMA, "candidate_id": context.candidate.candidate_id,
              "family": FAMILY, "observation_id": delta["observation_id"], "attempt": delta["attempt"],
              "kind": delta["kind"], "protocol_id": delta["protocol_id"],
              "protocol_spec_sha256": delta["protocol_spec_sha256"], "frozen": frozen}
    path = _write_launch(output, launch)
    return BackendCommand(argv=[runtime["python"], "-m", "trex.observations.boltz2_worker", str(path)],
                          output_dir=output, env={"CUDA_VISIBLE_DEVICES": str(context.gpu_id)})


def parse(directory, context):
    from ..methods.contracts import inside
    directory = Path(directory)
    launch = _read_launch(directory, context)
    frozen = launch["frozen"]
    validate_runtime(frozen["predictor_runtime"], frozen["sequence_input"])
    path = directory / "boltz2_completed.json"
    result = json.loads(path.read_text())
    if result.get("launch_sha256") != _sha(directory / "observation_launch.json"):
        raise ValueError("Boltz-2 result belongs to another launch")
    samples = result["samples"]
    seen = set()
    for sample in samples:
        if sample["seed"] not in frozen["sample_seeds"] or sample["model"] != "boltz2" or sample["seed"] in seen:
            raise ValueError("Unexpected/duplicate Boltz-2 sample")
        seen.add(sample["seed"])
        for name in (sample['pdb'], sample['confidence'], sample['assessment']):
            if name not in sample['files']:
                raise ValueError("Unhashed Boltz-2 artifact")
        for name, sha in sample["files"].items():
            if _sha(inside(directory, name)) != sha:
                raise ValueError("Boltz-2 completed artifact changed")
    planned = len(frozen["sample_seeds"])
    return [ResultRecord(result_id=FAMILY + "_" + digest(launch)[:24], parent_ids=list(context.parent_ids),
        target_id=context.target_id, method_family=FAMILY, 
        metrics={FAMILY + "_completed_samples": float(len(samples)), FAMILY + "_planned_samples": float(planned)},
        gpu_h=0., exit_status="ok", tick_id=context.tick_id,
        bins={"evaluation_status": "native_complete" if len(samples) == planned else "native_partial",
              "observation_id": launch["observation_id"], "observation_kind": launch["kind"],
              "protocol_id": launch["protocol_id"], "role": "advisory_observation", "canonical_primary": "false"},
        artifacts={"method_launch": str((directory / "observation_launch.json").resolve()),
                   "samples": json.dumps(samples), "output_dir": str(directory.resolve())})]


def boltz2_observation():
    return BackendAdapter(capability=Capability(family=FAMILY, default_operator_id=FAMILY,
        default_lane_id="advisory_observation", default_cost_class="diagnostic",
        runtime_bucket_id="rb_observation_boltz2_v1", availability="available",
        allowed_params={"num_evaluations": (1, 1)}, integer_params=frozenset({"num_evaluations"}),
        role="refilter", requires_parent_pdb=True, outputs_diagnostic_only=True,
        notes="Official Boltz-2 target-MSA/binder-single-sequence cross-prediction; explicit ledger request, raw advisory metrics only."),
        build_command=build, parse_output=parse, budget_parameters=("num_evaluations",),
        budget_defaults={"num_evaluations": 1}, eval_budget_cap=1, hard_ceiling_seconds=7200,
        evidence_kind="independent_evaluation")
