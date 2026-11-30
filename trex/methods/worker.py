"""Slurm/local worker; one process group, charged once by the host ledger."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .contracts import (
    canonical_pdb, digest, environment_hash, finite_metrics, inside, integration_hash, sha256,
    verify_assets, write_json,
)
from .catalog import definition_for, load_definition, import_plugin


def publish(root, launch, index, binder, cif, metrics, extra, files):
    """Publish one completed output once, even when two processes collect it.

    The worker and the controller's incremental parse (definition.collect)
    may collect the same native output at the same time. Publishing holds an
    exclusive lock on the output directory, and an index whose completion marker
    already exists for this launch.json was published completely by the other
    process and is kept. Any other existing marker is replaced.
    """
    from ..identity import exclusive_lock
    root = Path(root)
    with exclusive_lock(root / ".publish.lock"):
        if _published_for_launch(root / f"completed_{index:04d}.json", root / "launch.json"):
            return
        _publish(root, launch, index, binder, cif, metrics, extra, files)


def _published_for_launch(marker, launch_path):
    try:
        return json.loads(marker.read_text()).get("launch_sha256") == sha256(launch_path)
    except (OSError, ValueError, AttributeError):
        return False


def _publish(root, launch, index, binder, cif, metrics, extra, files):
    from ..design_contracts import check_generated_binder
    from .critic import critic_policy
    check_generated_binder(binder)
    family = launch["family"]
    pdb = root / f"complex_{index}.pdb"
    canonical_pdb(cif, pdb, launch["target"], binder)
    metrics = finite_metrics({family + "_" + key: value for key, value in metrics.items()})
    assessment = root / f"assessment_{index}.json"
    report = {
        "schema": "trex.method-assessment.v1", "status": "completed", "family": family,
        "target_id": launch["target_id"], "target_sequence": launch["target"]["sequence"],
        "binder_sequence": binder, "protocol_sha256": launch["protocol_sha256"],
        "protocol": launch["protocol"], "seed": launch["seed"] + index,
        "parent": launch["parent"], "metrics": metrics,
        "limitations": ["prediction_not_affinity_or_pH_selectivity",
                        "model_confidence_thresholds_not_interchangeable"],
    }
    policy = critic_policy(launch)
    if policy is not None:
        report["critic_policy"] = policy
    if report.keys() & extra.keys():
        raise ValueError("Plugin assessment extras overwrite protected provenance")
    write_json(assessment, {**report, **extra})
    all_files = set(files) | {cif, pdb, assessment}
    write_json(root / f"completed_{index:04d}.json", {
        "status": "completed", "launch_sha256": sha256(root / "launch.json"),
        "binder_sequence": binder, "pdb": pdb.name, "assessment": assessment.name,
        "metrics": metrics, "files": {
            str(path.relative_to(root)): sha256(path) for path in sorted(all_files)},
    })


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    import numpy as np
    return np.asarray(value)


def run_ipsae(root, launch, pdb, pae, plddt, iptm):
    """Use the operator-pinned official script; report availability explicitly."""
    runtime = launch["runtime"]
    script = runtime.get("ipsae_script")
    if not script:
        return {}, {"ipSAE": "not_run: pinned official script not configured"}, []
    script_path = Path(script).absolute()
    if str(script_path) not in runtime["assets"]:
        raise ValueError("ipSAE script must be in the verified asset manifest")
    raw = root / "ipsae_input.json"
    write_json(raw, {"pae": pae.tolist(), "plddt": (plddt * 100).tolist(), "iptm": iptm})
    subprocess.run([sys.executable, str(script_path), str(raw), str(pdb), "10", "10"],
                   cwd=root, check=True)
    rows = []
    files = [raw]
    for path in sorted(root.glob("*.txt")):
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not lines or not {"Chn1", "Chn2", "Type", "ipSAE"} <= set(lines[0].split()):
            continue
        files.append(path)
        keys = lines[0].split()
        rows.extend(dict(zip(keys, line.split())) for line in lines[1:] if line.strip())
    matched = [r for r in rows if r.get("Type") == "max" and {r.get("Chn1"), r.get("Chn2")} == {"A", "B"}]
    if len(matched) != 1:
        raise ValueError("Official ipSAE output missing or ambiguous")
    return {"ipsae_pae10_dist10": float(matched[0]["ipSAE"])}, {
        "ipSAE": "completed", "ipSAE_interpretation": "ESMFold2 diagnostic; AF2/AF3 thresholds not transferred"}, files


def run_fold(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_esmfold2.native").run_fold(*args, **kwargs)

def _serializable(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_esmfold2.native")._serializable(*args, **kwargs)

def _critic_report(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_esmfold2.native")._critic_report(*args, **kwargs)

def run_design(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_esmfold2.native").run_design(*args, **kwargs)

def guideflip_settings(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_guideflip.native").guideflip_settings(*args, **kwargs)

def _guideflip_pose(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_guideflip.native")._guideflip_pose(*args, **kwargs)

def collect_guideflip(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_guideflip.native").collect_guideflip(*args, **kwargs)

def run_guideflip(*args, **kwargs):
    """Compatibility alias; the native implementation is plugin-owned."""
    return import_plugin("trex_guideflip.native").run_guideflip(*args, **kwargs)

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("Usage: python -m trex.methods.worker LAUNCH_JSON")
    path = Path(argv[0]).resolve()
    root = path.parent
    stage = "validate_input"
    try:
        launch = json.loads(path.read_text())
        if launch["protocol_sha256"] != digest(launch["protocol"]):
            raise ValueError("Protocol hash mismatch")
        if sha256(inside(root, launch["target"]["file"])) != launch["target"]["sha256"]:
            raise ValueError("Target hash mismatch")
        if launch["parent"] and sha256(inside(root, launch["parent"]["file"])) != launch["parent"]["sha256"]:
            raise ValueError("Parent hash mismatch")
        revision = subprocess.check_output(
            ["git", "-C", launch["runtime"]["repo"], "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", launch["runtime"]["repo"], "status", "--porcelain", "--untracked-files=no"], text=True)
        if revision != launch["runtime"]["revision"] or dirty:
            raise ValueError("Upstream source changed after launch")
        if environment_hash(launch["runtime"]) != launch["protocol"]["environment_sha256"]:
            raise ValueError("Backend Python environment changed after launch")
        if integration_hash() != launch["protocol"]["integration_sha256"]:
            raise ValueError("Method integration changed after launch")
        if sha256(__file__) != launch["protocol"]["worker_sha256"]:
            raise ValueError("Worker source changed after launch")
        definition = (load_definition(launch["method_provider"], launch["family"])
                      if "method_provider" in launch else definition_for(launch["family"]))
        if definition.source_hash() != launch["protocol"].get("plugin_source_sha256"):
            raise ValueError("Plugin source changed or launch predates plugin qualification")
        definition.validate_environment(launch["runtime"])
        # Assets whose stat identity equals the launch's verified record are not re-read.
        if verify_assets(launch["runtime"], launch["family"], definition=definition,
                         verified=launch.get("asset_identity")) != launch["protocol"]["asset_digest"]:
            raise ValueError("Runtime assets changed after launch")
        for name, expected in launch["protocol"].get("resource_environment", {}).items():
            if os.environ.get(name) != expected:
                raise ValueError(f"Worker resource setting changed: {name}")
        stage = launch["family"]
        definition.run(root, launch)
    except Exception as exc:
        write_json(root / "failure.json", {
            "status": "failed", "stage": stage, "exception": type(exc).__name__,
            "message": str(exc), "traceback": traceback.format_exc(),
        })
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
