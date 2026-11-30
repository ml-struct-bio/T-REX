#!/usr/bin/env python3
"""Operator tool for advisory observation protocols (CPU only; no GPU/model/LLM).

Subcommands
  receipt        Write an observation-qualification receipt after the reviewer has
                 inspected the evidence (GPU smoke for mouse and complex prediction, receipt checks for energy decomposition).
  prediction-pose-policy       Write a qualification receipt for a named prediction-pose policy.
  prepare-complex-prediction / verify-complex-prediction        Complex-prediction multichain qualification smoke: prepare (CPU) / verify after the GPU run.

A receipt is evidence of a review, not of biological validity. ``qualified`` must
only be written after the protocol's GPU qualification evidence exists; the CPU
probes here do not qualify any predictor.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trex.af2_observation import file_sha256  # noqa: E402
from trex.identity import digest  # noqa: E402
from trex.observations import protocols  # noqa: E402


def _write(path, value):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"written": str(path), "sha256": file_sha256(path)}, indent=2))


def _bound_sources(protocol_id):
    """Observation sources bound by closure (trex.closure.v1) from the protocol scope."""
    from trex.qualification import receipts
    from trex.qualification.scopes import observation_scope
    roots, data = observation_scope(protocols.REPOSITORY_ROOT, protocol_id)
    sources, record = receipts.bind(protocols.REPOSITORY_ROOT, roots, data)
    return {"source_files": sources, "source_closure": record}


def receipt(args):
    config = json.loads(Path(args.tranche_config).read_text())
    spec = protocols.spec(args.protocol_id)
    value = {"schema": protocols.QUALIFICATION_SCHEMA, "protocol_id": args.protocol_id, "kind": spec["kind"],
             "status": args.status, "protocol_spec_sha256": protocols.spec_sha256(args.protocol_id),
             "target_profile_sha256": digest(config["target_profile"]),
             "evaluator_profile_sha256": digest(config["evaluator_profile"]),
             **_bound_sources(args.protocol_id),
             "runtime_files": {str(Path(p).resolve()): file_sha256(Path(p)) for p in args.runtime_file},
             "evidence": [{"path": str(Path(p).resolve()), "sha256": file_sha256(Path(p))} for p in args.evidence],
             "reviewer": args.reviewer, "rationale": args.rationale,
             "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "experimental_endpoints": "unmeasured"}
    if args.runtime_identity:
        value["runtime_identity"] = json.loads(Path(args.runtime_identity).read_text())
    if args.status == "qualified" and not args.evidence:
        raise SystemExit("A qualified receipt must cite its qualification evidence")
    _write(Path(args.out), value)


def r_policy(args):
    profile = protocols.r_pose_profile(args.profile_id)
    value = {"schema": "trex.r-pose-policy-qualification.v1", "r_pose_policy_id": args.profile_id,
             "profile_sha256": digest(profile), "status": args.status, "reviewer": args.reviewer,
             "rationale": args.rationale,
             "evidence": [{"path": str(Path(p).resolve()), "sha256": file_sha256(Path(p))} for p in args.evidence],
             "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if args.status == "qualified" and not args.evidence:
        raise SystemExit("A qualified pose policy must cite its qualification evidence")
    _write(Path(args.out), value)


def _shell(command, path):
    """Worker script for a prepared launch.

    Only valid shell variable names are exported. Exported bash functions arrive in
    the process environment as ``BASH_FUNC_<name>%%`` (e.g. Lmod ``module``/``ml`` on
    cluster compute nodes); ``export`` rejects such names, which would abort the script
    under ``set -e`` before the worker runs. They are not inputs of any worker.
    """
    import re
    import shlex
    text = "#!/usr/bin/env bash\nset -euo pipefail\n"
    if getattr(command, "cwd", None):
        text += "cd -- " + shlex.quote(str(command.cwd)) + "\n"
    for name, value in dict(getattr(command, "env", None) or getattr(command, "environment", {})).items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            continue
        text += "export " + name + "=" + shlex.quote(str(value)) + "\n"
    text += "exec " + shlex.join(list(command.argv)) + "\n"
    Path(path).write_text(text)


def r_prepare(args):
    """Qualification-smoke launch of the multichain R method (prepared on CPU, never executed here)."""
    from trex.backend_extensions import BackendLaunchContext
    from trex.identity import pose_identity
    from trex.methods.adapters import build_launch
    from trex.methods.catalog import load_definition
    from trex.methods.contracts import digest as method_digest, write_json
    from trex.observations.identity import r_sequence_input
    from trex.schemas import ActionCandidate, TargetConstraint
    chains = args.chains.split(",")
    design = pose_identity(Path(args.design_pdb), target_chains=tuple(chains), binder_chain=args.binder_chain)
    # The admission construction (positional labels), so the smoke runs the campaign's input plan.
    spec_input, _ = r_sequence_input(chains, [design["chain_sequences"][c] for c in chains],
                                     design["chain_sequences"][args.binder_chain])
    from trex.observations.requests import _r_sample_plan
    sample_config = {}
    if getattr(args, "sample_seeds", None):
        sample_config["sample_seeds"] = [int(s) for s in args.sample_seeds.split(",")]
    if getattr(args, "sample_models", None):
        sample_config["sample_models"] = args.sample_models.split(",")
    protocol_id = getattr(args, "protocol_id", "esmfold2_complex_prediction")
    seeds, models = _r_sample_plan(protocols.spec(protocol_id), sample_config)
    definition = load_definition("trex_esmfold2_r.adapter:definition", "esmfold2_r_multichain")
    candidate = ActionCandidate(candidate_id=args.candidate_id, hypothesis_refs=[], parent_result_id="qualification_parent",
                                method_family="esmfold2_r_multichain", config_delta={})
    context = BackendLaunchContext(candidate=candidate, output_root=Path(args.output), gpu_id="0", length_range=(25, 250),
                                   target=TargetConstraint(args.target_id, "protein", chain_ids=chains),
                                   target_pdb=Path(args.target_pdb), parent_pdb=Path(args.design_pdb),
                                   parent_result_id="qualification_parent", target_chains_csv=",".join(chains))
    command = build_launch(context, qualification_smoke=True, definition=definition)
    path = command.output_dir / "launch.json"
    launch = json.loads(path.read_text())
    launch["seed"] = seeds[0]
    launch["protocol"]["observation"] = {"observation_id": "qualification_smoke", "protocol_id": protocol_id,
                                         "protocol_spec_sha256": protocols.spec_sha256(protocol_id),
                                         "sample_seeds": seeds,
                                         "sample_models": models,
                                         "sequence_input": spec_input}
    launch["protocol_sha256"] = method_digest(launch["protocol"])
    write_json(path, launch)
    _shell(command, command.output_dir / "worker.sh")
    print(json.dumps({"prepared": str(command.output_dir), "launch_sha256": file_sha256(path), "executed": False}))


def r_verify(args):
    """After the GPU smoke: verify every planned sample, compute raw pose diagnostics, write receipts."""
    from trex.methods import adapters
    from trex.methods.contracts import complex_identity, inside, sha256, write_json
    from trex.methods.output_contract import validate_completion
    from trex.observations import r_pose
    directory = Path(args.output)
    launch = json.loads((directory / "launch.json").read_text())
    seeds = launch["protocol"]["observation"]["sample_seeds"]
    models = launch["protocol"]["observation"].get("sample_models", ["esmfold2_full"])
    chains = [c for c, _ in launch["protocol"]["observation"]["sequence_input"]["chains"]][:-1]
    sequences = {c: s for c, s in launch["protocol"]["observation"]["sequence_input"]["chains"]}
    binder_label = launch["protocol"]["observation"]["sequence_input"]["chains"][-1][0]
    # Positional input labels -> the design's (campaign) target chains, in launch target order.
    design_chains = [e["chain"] for e in launch["target"].get("chains", [launch["target"]])]
    spec = protocols.spec(launch["protocol"]["observation"]["protocol_id"])
    samples = []
    for path in sorted(directory.glob("completed_*.json")):
        row = json.loads(path.read_text())
        for name, expected in row["files"].items():
            if sha256(inside(directory, name)) != expected:
                raise SystemExit(f"Changed artifact {name}")
        report = json.loads(inside(directory, row["assessment"]).read_text())
        validate_completion(launch, row, report, refilter=True)
        complex_identity(inside(directory, row["pdb"]), launch["target"]["sequence"], row["binder_sequence"])
        import numpy as np
        with np.load(inside(directory, report["confidence_file"]), allow_pickle=False) as arrays:
            confidence = {k: arrays[k] for k in arrays.files}
        diagnostics = r_pose.sample_diagnostics(
            prediction=inside(directory, row["pdb"]), reference=Path(args.design_pdb), campaign=chains,
            prediction_binder=binder_label, reference_map=dict(zip(chains, design_chains)),
            reference_binder=args.binder_chain,
            sequences={**{c: sequences[c] for c in chains}, "binder": sequences[binder_label]}, confidence=confidence,
            chain_policy=spec.get("chain_policy", "prepared_chain_identity_v1"))
        samples.append({"seed": report["sample_seed"], "model": report.get("esmfold2_checkpoint", "esmfold2_full"),
                        "diagnostics": diagnostics})
    expected = sorted((model, seed) for model in models for seed in seeds)
    status = "passed" if sorted((s["model"], s["seed"]) for s in samples) == expected else "failed"
    report = {"schema": "trex.r-observation-smoke.v1", "status": status, "samples": samples, "planned_seeds": seeds,
              "planned_models": models, "launch_sha256": sha256(directory / "launch.json"), "pose_support": "inconclusive_or_unavailable",
              "interpretation": "Execution/mapping qualification only; pose labels need a separately qualified policy."}
    write_json(directory / "r_smoke_report.json", report)
    if status != "passed":
        raise SystemExit("Not every planned sample completed")
    identity = {k: launch["protocol"][k] for k in ("asset_digest", "environment_sha256", "plugin_source_sha256",
                                                  "integration_sha256", "worker_sha256")}
    write_json(directory / "runtime_identity.json", identity)
    write_json(directory / "gpu_qualification.json", {**{k: identity[k] for k in identity}, "status": "passed",
               "family": "esmfold2_r_multichain", "adapter_sha256": sha256(adapters.__file__),
               "evidence_report": str(directory / "r_smoke_report.json"),
               "evidence_report_sha256": sha256(directory / "r_smoke_report.json"),
               "limitation": "one multichain R smoke; no pose-label qualification"})
    print(json.dumps({"status": status, "receipts": ["gpu_qualification.json", "runtime_identity.json"]}))


def main(argv=None):

    def protocol_argument(value):
        return (value)

    def public_protocol_choices(values):
        return sorted({(value) for value in values})

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("receipt")
    p.add_argument("--protocol-id", required=True, type=protocol_argument, choices=public_protocol_choices(protocols.registered()))
    p.add_argument("--tranche-config", required=True, help="campaign tranche_controller_config.json")
    p.add_argument("--status", required=True, choices=["qualified", "qualification_only", "unqualified"])
    p.add_argument("--reviewer", required=True)
    p.add_argument("--rationale", required=True)
    p.add_argument("--evidence", action="append", default=[])
    p.add_argument("--runtime-file", action="append", default=[])
    p.add_argument("--runtime-identity", help="JSON with asset_digest, environment_sha256, plugin_source_sha256, "
                                              "integration_sha256, worker_sha256 (R only)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=receipt)
    p = sub.add_parser("prediction-pose-policy", aliases=["r-policy"], help="Qualify a prediction pose policy; r-policy is an alias")
    p.add_argument("--profile-id", required=True)
    p.add_argument("--status", required=True, choices=["qualified", "unqualified"])
    p.add_argument("--reviewer", required=True)
    p.add_argument("--rationale", required=True)
    p.add_argument("--evidence", action="append", default=[])
    p.add_argument("--out", required=True)
    p.set_defaults(func=r_policy)
    p = sub.add_parser("prepare-complex-prediction", aliases=["r-prepare"], help="Prepare complex-prediction qualification; r-prepare is an alias")
    p.add_argument("--protocol-id", type=protocol_argument, choices=public_protocol_choices(["esmfold2_complex_prediction"]), default=protocol_argument("esmfold2_complex_prediction"))
    p.add_argument("--sample-seeds", help="Contiguous seed range, e.g. 0,1,2; default frozen protocol")
    p.add_argument("--sample-models", help="Comma-separated qualified checkpoint names; default full")
    p.add_argument("--target-pdb", required=True)
    p.add_argument("--target-id", required=True)
    p.add_argument("--design-pdb", required=True)
    p.add_argument("--chains", default="A,B,C")
    p.add_argument("--binder-chain", default="D")
    p.add_argument("--candidate-id", default="R_esmfold2_v1_qualification")
    p.add_argument("--output", required=True)
    p.set_defaults(func=r_prepare)
    p = sub.add_parser("verify-complex-prediction", aliases=["r-verify"], help="Verify complex-prediction output; r-verify is an alias")
    p.add_argument("--output", required=True)
    p.add_argument("--design-pdb", required=True)
    p.add_argument("--binder-chain", default="D")
    p.set_defaults(func=r_verify)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
