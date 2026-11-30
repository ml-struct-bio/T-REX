"""Native method implementation; imported only when executing or parsing."""
from __future__ import annotations
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from trex.methods.contracts import (
    guideflip_validators,
    canonical_pdb, complex_identity, digest, finite_metrics, inside, sha256,
    validate_critics, write_json,
)
from trex.methods.geometry import pae_metrics, pose_agreement, verify_token_order
from trex.methods.worker import publish, _array, run_ipsae
from .constants import OBJECTIVE_PROFILES

def guideflip_settings(root, launch):
    runtime = launch["runtime"]
    required = guideflip_validators(runtime)
    af3 = runtime.get("af3", {})
    if "af3" in required and not all(af3.get(key) for key in ("python", "script", "model_dir")):
        raise ValueError("GuideFlip full protocol requires AF3 runtime paths")
    profile = launch.get("search_parameters", {}).get("objective_profile", "native_v1")
    if type(profile) is not str or profile not in OBJECTIVE_PROFILES:
        raise ValueError("Unknown GuideFlip objective profile")
    if launch.get("protocol", {}).get("search_parameters", {"objective_profile": profile}) != {"objective_profile": profile}:
        raise ValueError("GuideFlip objective profile differs from recorded protocol")
    return {"name": "trex_design", "target": str(inside(root, launch["target"]["file"])),
            "target_chain": launch["target"]["chain"],
            "hotspot": ",".join(launch["hotspots_author"]) or None,
            "rm_target": False, "binder_len": launch["length_range"],
            "trajectories": launch["count"], "config": OBJECTIVE_PROFILES[profile],
            "filters": {key: {"enabled": key in required} for key in ("af2", "af3", "af2_monomer")},
            "af3": af3}



def _guideflip_pose(root, source, target, binder, report, index):
    """Keep the native five-model ensemble; use its first pose deterministically."""
    from Bio.PDB import PDBIO, PDBParser
    from trex.methods.contracts import residues, sequence
    models = list(PDBParser(QUIET=True).get_structure("native_af2", str(source)))
    if (report.get("model_count") != 5 or len(models) != 5
            or report.get("score_aggregation") != "five_model_mean"):
        raise ValueError("GuideFlip AF2 ensemble count/score aggregation mismatch")
    for model in models:
        chains = [sequence(chain) for chain in model if residues(chain)]
        if len(chains) != 2 or chains.count(target) != 1 or chains.count(binder) != 1:
            raise ValueError("GuideFlip AF2 ensemble target/binder identity mismatch")
    selected = root / f"guideflip_af2_first_{index}.pdb"
    writer = PDBIO()
    writer.set_structure(models[0])
    writer.save(str(selected))
    complex_identity(selected, target, binder)
    return selected, {"canonical_pose_source": "first_native_AF2_validation_model",
                      "canonical_pose_model_serial": models[0].serial_num,
                      "native_af2_model_count": len(models),
                      "native_metric_aggregation": "five_model_mean",
                      "native_af2_ensemble": str(source.relative_to(root))}



def collect_guideflip(root, launch):
    native = root / "native"
    for index, path in enumerate(sorted((native / "design").glob("*_seed*.json"))):
        generation = json.loads(path.read_text())
        index = int(generation["seed"]) - launch["seed"]
        if not 0 <= index < launch["count"]:
            raise ValueError("GuideFlip seed outside requested range")
        if (root / f"completed_{index:04d}.json").exists():
            continue
        if not generation.get("design_complete") or generation.get("generation_status") != "completed":
            continue
        if generation.get("target_sequence") != launch["target"]["sequence"]:
            raise ValueError("GuideFlip target identity mismatch")
        required = guideflip_validators(launch["runtime"])
        if set(generation["validation_backends"]) != required:
            raise ValueError("GuideFlip native validators were disabled or changed")
        validations = {}
        files = [path]
        for backend in sorted(required):
            report_path = native / "filter" / backend / path.name
            if not report_path.is_file():
                break
            report = json.loads(report_path.read_text())
            if report.get("validation_status") != "completed":
                break
            if report.get("sequence") != generation["sequence"]:
                raise ValueError("GuideFlip validator used a different sequence")
            validations[backend] = report
            files.append(report_path)
        if len(validations) != len(required):
            continue
        ensemble = native / "filter/af2" / (path.stem + ".pdb")
        af2 = validations["af2"]
        pdb, pose_info = _guideflip_pose(
            root, ensemble, launch["target"]["sequence"], generation["sequence"], af2, index)
        files.append(ensemble)
        publish(root, launch, index, generation["sequence"], pdb,
                {key: float(af2[key]) for key in ("interface_ptm", "binder_plddt", "ipae_min", "irmsd")},
                {"native_validations": validations, "target_template_retained": True, **pose_info,
                 "validation_protocol": launch["runtime"].get("guideflip_validation_protocol", "native_af3_v1"),
                 "af3_status": "completed" if "af3" in required else "not_requested",
                 "downstream_assessments_pending": [] if "af3" in required else ["canonical_AF2", "esmfold2_full"]},
                files)



def run_guideflip(root, launch):
    runtime = launch["runtime"]
    settings = root / "settings.json"
    write_json(settings, guideflip_settings(root, launch))
    command = [sys.executable, str(Path(runtime["repo"]) / "design.py"),
               "--settings", str(settings), "--output", str(root / "native"),
               "--trajectories", str(launch["count"]), "--seed", str(launch["seed"]),
               "--alphafold-params", runtime["af2_params"],
               "--prior-checkpoint", runtime["prior_checkpoint"]]
    # The host worker group accounts for this process and its children once.
    result = subprocess.run(command, cwd=runtime["repo"])
    collect_guideflip(root, launch)
    if result.returncode:
        raise RuntimeError(f"GuideFlip exited with status {result.returncode}; completed results retained")
    if not list(root.glob("completed_*.json")):
        raise RuntimeError("GuideFlip returned no fully validated completed design; inspect native failure/validation JSON")
